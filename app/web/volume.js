// Full-volume downloads remain in this browser tab until inputs change or it closes.
let maskUrl = null;

function clearVolume() {
  if (maskUrl) URL.revokeObjectURL(maskUrl);
  maskUrl = null;
  $('downloadMask').hidden = true;
  $('downloadMask').removeAttribute('href');
  $('volumeStatus').textContent = 'Export all slices at original dimensions. Ground truth is used only in the slice explorer.';
  $('volumeStatus').classList.remove('error');
}

async function runVolume() {
  if (busy) return;
  const modelId = ids();
  const form = new FormData();
  form.append('model_id', modelId);
  if (source === 'upload') {
    if (!$('flair').files.length || ($('modality').value === 'flair_t1ce' && !$('t1ce').files.length)) {
      $('volumeStatus').textContent = 'Choose FLAIR and, for a two-channel model, aligned T1ce.';
      $('volumeStatus').classList.add('error');
      return;
    }
    for (const id of ['flair', 't1ce']) {
      if ($(id).files[0]) form.append(id, $(id).files[0]);
    }
  }
  clearVolume();
  busy = true;
  const controls = ['run', 'runVolume', 'architecture', 'modality', 'sliceInput',
    'sliceSlider', 'demoSource', 'uploadSource', 'flair', 't1ce', 'segmentation'];
  for (const id of controls) $(id).disabled = true;
  $('runVolume').textContent = 'Processing every slice…';
  $('volumeStatus').textContent = 'Running full-volume CPU inference. Keep this tab open; this may take a minute or longer.';
  try {
    const response = await fetch(source === 'demo' ? '/demo-volume' : '/predict-volume', {
      method: 'POST', body: form,
    });
    if (!response.ok) {
      const data = await response.json();
      throw new Error(typeof data.detail === 'string' ? data.detail : 'Volume request failed. Check your inputs.');
    }
    const blob = await response.blob();
    maskUrl = URL.createObjectURL(blob);
    $('downloadMask').href = maskUrl;
    $('downloadMask').download = `${modelId}_mask.nii.gz`;
    $('downloadMask').hidden = false;
    const forward = Number(response.headers.get('X-Forward-Ms')) / 1000;
    const processing = Number(response.headers.get('X-Processing-Ms')) / 1000;
    const slices = response.headers.get('X-Slices-Processed');
    const shape = response.headers.get('X-Volume-Shape').split(',').join(' × ');
    $('volumeStatus').textContent = `${modelId} · ${slices} slices · ${shape}. Forward: ${forward.toFixed(2)} s; processing/export: ${processing.toFixed(2)} s. BraTS labels 0, 1, 2, 4. Download ready; slice scores are unchanged.`;
  } catch (error) {
    $('volumeStatus').textContent = error.message;
    $('volumeStatus').classList.add('error');
  } finally {
    busy = false;
    for (const id of controls) $(id).disabled = false;
    $('sliceSlider').disabled = !result;
    $('runVolume').innerHTML = 'Run full volume <span>↓</span>';
  }
}

$('runVolume').onclick = runVolume;
window.addEventListener('pagehide', clearVolume);
