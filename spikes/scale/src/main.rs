//! Phase 0 spike: exact (flat) search over N x D vectors, f32 and f16, memory-mapped.
//! scale <dir> <n> <dim> [queries]
//! Vectors are random unit vectors, so this measures speed and memory, not retrieval quality.

use anyhow::Result;
use half::f16;
use memmap2::Mmap;
use rayon::prelude::*;
use std::arch::x86_64::*;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn unit(&mut self, d: usize) -> Vec<f32> {
        let v: Vec<f32> = (0..d).map(|_| self.next()).collect();
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.iter().map(|x| x / n).collect()
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    unsafe {
        let mut acc = _mm256_setzero_ps();
        let n = a.len() / 8 * 8;
        let mut i = 0;
        while i < n {
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(a.as_ptr().add(i)), _mm256_loadu_ps(b.as_ptr().add(i)), acc);
            i += 8;
        }
        let mut t = [0f32; 8];
        _mm256_storeu_ps(t.as_mut_ptr(), acc);
        let mut s: f32 = t.iter().sum();
        while i < a.len() {
            s += a[i] * b[i];
            i += 1;
        }
        s
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f16(a: &[f16], q: &[f32]) -> f32 {
    unsafe {
        let mut acc = _mm256_setzero_ps();
        let n = a.len() / 8 * 8;
        let mut i = 0;
        while i < n {
            let h = _mm_loadu_si128(a.as_ptr().add(i) as *const __m128i);
            acc = _mm256_fmadd_ps(_mm256_cvtph_ps(h), _mm256_loadu_ps(q.as_ptr().add(i)), acc);
            i += 8;
        }
        let mut t = [0f32; 8];
        _mm256_storeu_ps(t.as_mut_ptr(), acc);
        let mut s: f32 = t.iter().sum();
        while i < a.len() {
            s += a[i].to_f32() * q[i];
            i += 1;
        }
        s
    }
}

fn topk(scores: &mut Vec<(f32, u32)>, k: usize) -> Vec<u32> {
    scores.select_nth_unstable_by(k, |a, b| b.0.partial_cmp(&a.0).unwrap());
    let mut top: Vec<(f32, u32)> = scores[..k].to_vec();
    top.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    top.iter().map(|x| x.1).collect()
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (dir, n, d) = (a[0].clone(), a[1].parse::<usize>()?, a[2].parse::<usize>()?);
    let nq = a.get(3).map(|x| x.parse().unwrap()).unwrap_or(20usize);
    let p32 = format!("{dir}/v{n}x{d}.f32");
    let p16 = format!("{dir}/v{n}x{d}.f16");
    if !std::path::Path::new(&p32).exists() {
        let t = Instant::now();
        let mut rng = Rng(0x9E3779B97F4A7C15);
        let mut w32 = BufWriter::with_capacity(1 << 22, File::create(&p32)?);
        let mut w16 = BufWriter::with_capacity(1 << 22, File::create(&p16)?);
        for _ in 0..n {
            let v = rng.unit(d);
            w32.write_all(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, d * 4) })?;
            let h: Vec<f16> = v.iter().map(|&x| f16::from_f32(x)).collect();
            w16.write_all(unsafe { std::slice::from_raw_parts(h.as_ptr() as *const u8, d * 2) })?;
        }
        println!("generated in {:.1} s", t.elapsed().as_secs_f64());
    }
    println!("{n} x {d}: f32 file {:.2} GB, f16 file {:.2} GB, threads {}", (n * d * 4) as f64 / 1e9, (n * d * 2) as f64 / 1e9, rayon::current_num_threads());

    let t = Instant::now();
    let m32 = unsafe { Mmap::map(&File::open(&p32)?)? };
    let m16 = unsafe { Mmap::map(&File::open(&p16)?)? };
    println!("mmap open {:.1} ms", t.elapsed().as_secs_f64() * 1000.0);
    let v32: &[f32] = unsafe { std::slice::from_raw_parts(m32.as_ptr() as *const f32, n * d) };
    let v16: &[f16] = unsafe { std::slice::from_raw_parts(m16.as_ptr() as *const f16, n * d) };

    // Queries: slightly perturbed copies of stored vectors, so there is a true nearest neighbour.
    let mut rng = Rng(42);
    let queries: Vec<Vec<f32>> = (0..nq)
        .map(|i| {
            let base = &v32[(i * 7919 % n) * d..(i * 7919 % n + 1) * d];
            let noise = rng.unit(d);
            let v: Vec<f32> = base.iter().zip(&noise).map(|(b, z)| b + 0.3 * z).collect();
            let nn = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            v.iter().map(|x| x / nn).collect()
        })
        .collect();

    let k = 100;
    let (mut t32, mut t16) = (Vec::new(), Vec::new());
    let (mut overlap, mut top1_same) = (0usize, 0usize);
    for (qi, q) in queries.iter().enumerate() {
        let t = Instant::now();
        let mut s: Vec<(f32, u32)> = (0..n).into_par_iter().map(|i| (unsafe { dot_f32(&v32[i * d..(i + 1) * d], q) }, i as u32)).collect();
        let a32 = topk(&mut s, k);
        let e32 = t.elapsed().as_secs_f64() * 1000.0;
        let t = Instant::now();
        let mut s: Vec<(f32, u32)> = (0..n).into_par_iter().map(|i| (unsafe { dot_f16(&v16[i * d..(i + 1) * d], q) }, i as u32)).collect();
        let a16 = topk(&mut s, k);
        let e16 = t.elapsed().as_secs_f64() * 1000.0;
        if qi == 0 {
            println!("first query (cold, pages read from disk): f32 {e32:.0} ms, f16 {e16:.0} ms");
        } else {
            t32.push(e32);
            t16.push(e16);
        }
        overlap += a16.iter().filter(|x| a32.contains(x)).count();
        top1_same += (a32[0] == a16[0]) as usize;
    }
    t32.sort_by(|a, b| a.partial_cmp(b).unwrap());
    t16.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("warm query, top {k}: f32 median {:.1} ms (max {:.1}), f16 median {:.1} ms (max {:.1})", t32[t32.len() / 2], t32[t32.len() - 1], t16[t16.len() / 2], t16[t16.len() - 1]);
    println!("f16 against f32: top-1 identical in {top1_same}/{nq} queries, top-{k} overlap {:.2}%", 100.0 * overlap as f64 / (nq * k) as f64);
    Ok(())
}
