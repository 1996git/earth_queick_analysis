document.addEventListener('DOMContentLoaded', function(){
  // Show spinner on form submit, but confirm for large horizons
  const WARN_HORIZON = 90; // warn if horizon is large
  document.querySelectorAll('form').forEach(function(form){
    form.addEventListener('submit', function(e){
      const horizonInput = form.querySelector('input[name=horizon]');
      if(horizonInput){
        const h = parseInt(horizonInput.value || '7', 10);
        if(h > WARN_HORIZON){
          const ok = confirm(`予測日数が大きい（${h}日）です。処理に時間がかかる可能性があります。続行しますか？`);
          if(!ok){
            e.preventDefault();
            return;
          }
        }
      }
      const spinner = document.getElementById('spinner-overlay');
      if(spinner) spinner.classList.add('show');
    });
  });

  // File preview for selects (include horizon param)
  const previewTarget = document.getElementById('file-preview');
  const horizonInput = document.querySelector('input[name=horizon]');
  function fetchPreviewFor(fname){
    if(!fname){ previewTarget.innerHTML = '' ; return Promise.resolve(); }
    const forecastForm = document.querySelector('form[method=post]:not([action])');
    const submitBtn = forecastForm ? forecastForm.querySelector('button[type=submit]') : null;
    const horizon = horizonInput ? Math.max(1, parseInt(horizonInput.value||'7',10)) : 7;
    return fetch(`/preview/${encodeURIComponent(fname)}?horizon=${encodeURIComponent(horizon)}`)
      .then(resp => {
        const rows = parseInt(resp.headers.get('X-Row-Count')||'0', 10);
        const maxH = parseInt(resp.headers.get('X-Max-Horizon')||'0', 10);
        const freq = resp.headers.get('X-Agg-Freq')||'';
        const detectedEnc = resp.headers.get('X-Detected-Encoding') || '';
        return resp.text().then(html => ({html, rows, maxH, freq, detectedEnc}));
      })
      .then(({html, rows, maxH, freq, detectedEnc}) => {
        previewTarget.innerHTML = html;
        let warn = document.getElementById('preview-warning');
        if(!warn){ warn = document.createElement('div'); warn.id = 'preview-warning'; previewTarget.parentNode.insertBefore(warn, previewTarget.nextSibling); }

        // insufficient rows
        if(rows < 2){
          if(submitBtn){ submitBtn.disabled = true; submitBtn.classList.remove('btn-primary'); submitBtn.classList.add('btn-secondary'); }
          warn.innerHTML = '<div class="text-danger">データが少ないため日次予測は行えません（少なくとも2行以上の集約行が必要）。</div>';
          return;
        }

        // horizon too big
        if(horizon > maxH){
          if(submitBtn){ submitBtn.disabled = true; }
          warn.innerHTML = `<div class="text-danger">選択された予測日数（${horizon}）がサーバ上の制限（最大 ${maxH} 日）を超えています。小さい値にしてください。</div>`;
          return;
        }

        // ok
        if(submitBtn){ submitBtn.disabled = false; submitBtn.classList.remove('btn-secondary'); submitBtn.classList.add('btn-primary'); }
        warn.innerHTML = '';
        // show detected encoding if present
        const encElId = 'preview-encoding';
        let encEl = document.getElementById(encElId);
        if(detectedEnc){
          if(!encEl){ encEl = document.createElement('div'); encEl.id = encElId; encEl.className = 'text-muted small'; previewTarget.parentNode.insertBefore(encEl, previewTarget.nextSibling); }
          encEl.innerText = `検出エンコーディング: ${detectedEnc}`;
        }else{
          if(encEl){ encEl.remove(); }
        }
      })
      .catch(err => { previewTarget.innerHTML = '<div class="text-danger">プレビューの取得に失敗しました</div>'; });
  }

  document.querySelectorAll('select[name=datafile]').forEach(function(sel){
    sel.addEventListener('change', function(){
      const fname = sel.value;
      const forecastForm = document.querySelector('form[method=post]:not([action])');
      const submitBtn = forecastForm ? forecastForm.querySelector('button[type=submit]') : null;
      if(!fname) {
        previewTarget.innerHTML = '' ;
        if(submitBtn){ submitBtn.disabled = false; }
        const warn = document.getElementById('preview-warning'); if(warn) warn.innerHTML = '';
        return;
      }
      fetchPreviewFor(fname);
    });
  });

  // when user changes horizon, refresh preview for selected file
  if(horizonInput){
    horizonInput.addEventListener('input', function(){
      const sel = document.querySelector('select[name=datafile]');
      if(sel && sel.value){ fetchPreviewFor(sel.value); }
    });
  }

  // --- merge page: preview concatenated files ---
  const mergeForm = document.getElementById('merge-form');
  if(mergeForm){
    const mergeButton = document.getElementById('merge-button');
    const previewTargetMerge = document.getElementById('merge-preview');
    function updateMergePreview(){
      const checked = Array.from(mergeForm.querySelectorAll('input[name=merge_files]:checked')).map(n=>n.value);
      const dedupe = mergeForm.querySelector('input[name=dedupe]') && mergeForm.querySelector('input[name=dedupe]').checked;
      if(checked.length===0){ previewTargetMerge.innerHTML = '<div class="text-muted">ファイルを選択してください</div>'; mergeButton.disabled = true; return; }
      const q = new URLSearchParams({files: checked.join(','), dedupe: dedupe});
      fetch('/merge_preview?'+q.toString()).then(r=>r.text()).then(html=>{ previewTargetMerge.innerHTML = html; mergeButton.disabled = false; })
        .catch(()=>{ previewTargetMerge.innerHTML = '<div class="text-danger">プレビューの取得に失敗しました</div>'; mergeButton.disabled = true; });
    }
    mergeForm.addEventListener('change', function(e){ updateMergePreview(); });
    // initial call
    updateMergePreview();
  }
});