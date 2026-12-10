//! The licence audit: every library in the dependency tree, for every platform, must be
//! usable in closed-source freeware. `cargo test` fails when one is under AGPL, GPL, LGPL,
//! a non-commercial licence, or anything not on the list below. A library offered under a
//! choice ("MIT OR LGPL-2.1") passes when one of the choices is on the list.
use std::process::Command;

/// Licences read and accepted. MPL-2.0 asks that changes to the library's own files be
/// published; Smriti uses those libraries unchanged.
const ALLOWED: &[&str] = &[
    "MIT", "MIT-0", "Apache-2.0", "Apache-2.0 WITH LLVM-exception", "BSD-2-Clause", "BSD-3-Clause", "0BSD", "ISC", "Zlib", "BSL-1.0",
    "Unicode-3.0", "Unicode-DFS-2016", "CC0-1.0", "Unlicense", "MPL-2.0", "CDLA-Permissive-2.0",
];

/// Whether an SPDX expression can be satisfied with licences from the list.
fn acceptable(expression: &str) -> bool {
    // Older crates write "MIT/Apache-2.0" for a choice.
    let text = expression.replace('/', " OR ").replace('(', " ( ").replace(')', " ) ");
    let tokens: Vec<&str> = text.split_whitespace().collect();
    let mut at = 0;
    let ok = any_of(&tokens, &mut at);
    ok && at == tokens.len()
}

fn any_of(tokens: &[&str], at: &mut usize) -> bool {
    let mut ok = all_of(tokens, at);
    while tokens.get(*at) == Some(&"OR") {
        *at += 1;
        ok |= all_of(tokens, at);
    }
    ok
}

fn all_of(tokens: &[&str], at: &mut usize) -> bool {
    let mut ok = one(tokens, at);
    while tokens.get(*at) == Some(&"AND") {
        *at += 1;
        ok &= one(tokens, at);
    }
    ok
}

fn one(tokens: &[&str], at: &mut usize) -> bool {
    match tokens.get(*at) {
        Some(&"(") => {
            *at += 1;
            let ok = any_of(tokens, at);
            if tokens.get(*at) == Some(&")") {
                *at += 1;
            }
            ok
        }
        Some(name) => {
            *at += 1;
            let mut licence = (*name).to_owned();
            if tokens.get(*at) == Some(&"WITH") {
                licence = format!("{licence} WITH {}", tokens.get(*at + 1).unwrap_or(&""));
                *at += 2;
            }
            ALLOWED.contains(&licence.as_str())
        }
        None => false,
    }
}

#[test]
fn the_reader_of_licence_expressions() {
    assert!(acceptable("MIT OR Apache-2.0"));
    assert!(acceptable("MIT/Apache-2.0"));
    assert!(acceptable("MIT OR Apache-2.0 OR LGPL-2.1-or-later"), "one usable choice is enough");
    assert!(acceptable("ISC AND (Apache-2.0 OR ISC) AND MIT"));
    assert!(acceptable("Apache-2.0 WITH LLVM-exception"));
    assert!(acceptable("(MIT OR Apache-2.0) AND Unicode-3.0"));
    assert!(!acceptable("AGPL-3.0-only"));
    assert!(!acceptable("GPL-3.0-or-later"));
    assert!(!acceptable("MIT AND LGPL-3.0"));
    assert!(!acceptable("CC-BY-NC-4.0"));
    assert!(!acceptable("GPL-2.0 WITH Classpath-exception-2.0"));
    assert!(!acceptable(""));
}

#[test]
fn every_library_has_a_licence_closed_source_freeware_may_use() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
    let out = Command::new(env!("CARGO")).args(["metadata", "--format-version", "1", "--locked"]).current_dir(root).output().expect("run cargo metadata");
    assert!(out.status.success(), "cargo metadata failed: {}", String::from_utf8_lossy(&out.stderr));
    let meta: serde_json::Value = serde_json::from_slice(&out.stdout).expect("cargo metadata prints JSON");
    let packages = meta["packages"].as_array().expect("a list of packages");
    assert!(packages.len() > 100, "the whole tree is listed");
    let mut refused = Vec::new();
    for p in packages {
        let name = p["name"].as_str().unwrap_or("");
        // Smriti's own crates carry no licence: they are not published.
        if name == "smriti" || name.starts_with("smriti-") {
            continue;
        }
        let licence = p["license"].as_str().unwrap_or("");
        if !acceptable(licence) {
            refused.push(format!("{name} {}: {}", p["version"].as_str().unwrap_or(""), if licence.is_empty() { "no licence stated" } else { licence }));
        }
    }
    assert!(refused.is_empty(), "libraries whose licence is not on the accepted list:\n{}", refused.join("\n"));
}
