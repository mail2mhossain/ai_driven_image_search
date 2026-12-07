const { invoke, convertFileSrc } = window.__TAURI__.core;
(async () => {
  const lines = [];
  try {
    const paths = await invoke('sample_images');
    lines.push(`command returned ${paths.length} paths`);
    await Promise.all(paths.map(p => new Promise(done => {
      const img = new Image();
      img.onload = () => { lines.push(`OK ${img.naturalWidth}x${img.naturalHeight} ${p}`); done(); };
      img.onerror = () => { lines.push(`REFUSED ${p}`); done(); };
      img.src = convertFileSrc(p);
      document.getElementById('grid').appendChild(img);
    })));
  } catch (e) { lines.push('ERROR ' + e); }
  await new Promise(r => setTimeout(r, 1500));
  await invoke('report', { lines });
})();
