// static/main.js
const facesContainer = document.getElementById('facesContainer');
const statusDiv = document.getElementById('status');
const facesCount = document.getElementById('facesCount');
const connectionStatus = document.getElementById('connectionStatus');
const zoneSizeEl = document.getElementById('zoneSize');
const focalEl = document.getElementById('focal');
const knownWidthEl = document.getElementById('knownWidth');
const applyCalBtn = document.getElementById('applyCal');
const unlockBtn = document.getElementById('unlock');
const calWithDistBtn = document.getElementById('calWithDist');
const knownDistEl = document.getElementById('knownDist');

let faces = [];
let locked_id = null;
let isEditingCalibration = false;

// Prevent background polling from overwriting while the user is typing
;[focalEl, knownWidthEl].forEach((el) => {
  if (!el) return;
  el.addEventListener('focus', () => { isEditingCalibration = true; });
  el.addEventListener('blur', () => { isEditingCalibration = false; });
});

async function fetchFaces(){
  try{
    const r = await fetch('/faces');
    const j = await r.json();
    faces = j.faces || [];
    locked_id = j.locked_face_id || null;
    if (!isEditingCalibration) {
      focalEl.value = Math.round(j.focal_length || 700);
      knownWidthEl.value = j.known_face_width_cm || 15;
    }
    renderFaces();
    connectionStatus.textContent = 'Live';
    connectionStatus.style.color = '#8bd8bd';
  }catch(e){
    // console.error(e);
    connectionStatus.textContent = 'Offline';
    connectionStatus.style.color = '#ff8e8e';
  }
}

function renderFaces(){
  facesContainer.innerHTML = '';
  if(!faces || faces.length === 0){
    facesContainer.textContent = 'No faces detected yet';
    statusDiv.textContent = 'Locked: ' + (locked_id ? locked_id : 'none');
    if (facesCount) facesCount.textContent = '0';
    return;
  }
  if (facesCount) facesCount.textContent = String(faces.length);
  faces.forEach((f, idx) => {
    const div = document.createElement('div');
    div.className = 'face-row';
    const isLocked = locked_id && f.id === locked_id;
    const dist = (f.distance_cm != null) ? Math.round(f.distance_cm) : null;
    const distBadge = dist != null ? `<span class="badge ${dist < 80 ? 'warn' : 'good'}">${dist} cm</span>` : `<span class="badge">-- cm</span>`;
    const offsetBadge = `<span class="badge">${f.offset_px} px</span>`;
    const lockBadge = isLocked ? `<span class="badge lock">Locked</span>` : '';
    div.innerHTML = `
      <div class="face-meta">
        <div class="face-title">Face ${f.id} ${lockBadge}</div>
        <div class="muted">${distBadge}${offsetBadge}</div>
      </div>
    `;
    const controls = document.createElement('div');
    const lockBtn = document.createElement('button');
    lockBtn.className = 'btn small';
    lockBtn.textContent = 'Lock';
    lockBtn.onclick = async () => {
      // call /lock
      await fetch('/lock', {
        method:'POST',
        headers:{'Content-Type':'application/json'},
        body: JSON.stringify({id: f.id})
      });
      await fetchFaces();
    };
    const unlockBtnLocal = document.createElement('button');
    unlockBtnLocal.className = 'btn small alt';
    unlockBtnLocal.textContent = 'Unlock';
    unlockBtnLocal.onclick = async () => {
      await fetch('/unlock', { method:'POST' });
      await fetchFaces();
    };
    controls.appendChild(lockBtn);
    controls.appendChild(unlockBtnLocal);
    div.appendChild(controls);
    facesContainer.appendChild(div);
  });
  statusDiv.textContent = 'Locked: ' + (locked_id ? locked_id : 'none');
}

applyCalBtn.onclick = async () => {
  const f = Number(focalEl.value);
  const k = Number(knownWidthEl.value);
  await fetch('/set_calibration', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body: JSON.stringify({ focal_length: f, known_face_width_cm: k })
  });
  alert('Calibration updated');
  isEditingCalibration = false;
  await fetchFaces();
};

unlockBtn.onclick = async () => {
  await fetch('/unlock', { method: 'POST' });
  await fetchFaces();
};

zoneSizeEl.oninput = async () => {
  const v = zoneSizeEl.value;
  await fetch('/set_target_zone', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body: JSON.stringify({ size: Number(v) })
  });
};

calWithDistBtn.onclick = async () => {
  const d = Number(knownDistEl.value);
  if(!d || d <= 0){ alert('Enter a valid distance in cm'); return; }
  const r = await fetch('/calibrate_with_distance', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body: JSON.stringify({ known_distance_cm: d })
  });
  const j = await r.json();
  if(j.ok){
    alert('Calibrated focal length: ' + Math.round(j.focal_length));
    await fetchFaces();
  } else {
    alert('Calibration failed: ' + (j.error || 'unknown'));
  }
};

// poll for faces
setInterval(fetchFaces, 250);
fetchFaces();
