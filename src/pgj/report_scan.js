/* Read-only teacher viewer. Only the selected student's page is ever requested. */
window.ReportScan = (() => {
  let active;
  function close() {
    active?.close();
  }

  function annotations(scan) {
    // Draw the dashed line last so that a shared whole-question box shows both decisions.
    const marks=scan.marks.slice().sort((a,b)=>Number(a.verdict==="review")-Number(b.verdict==="review"));
    const boxes=marks.map(({region:r,verdict,label})=>
      `<rect x="${r.x*1000}" y="${r.y*1000}" width="${r.width*1000}" height="${r.height*1000}"
        class="${verdict==="review"?"rp-box-review":"rp-box-wrong"}" vector-effect="non-scaling-stroke">
        <title>${esc(label)}</title></rect>`);
    return `<svg viewBox="0 0 1000 1000" preserveAspectRatio="none" aria-hidden="true">${boxes.join("")}</svg>`;
  }
  function legend(scan,unknown) {
    const text=[];
    for (const [type,cls,name,numbers] of [["incorrect","wrong","错题",scan.incorrect_questions],
        ["review","review","待定",scan.review_questions]]) {
      const missing=scan.unlocated.filter(m=>m.verdict===type);
      if (!numbers.length && !missing.length && !scan.marks.some(m=>m.verdict===type)) continue;
      const where=numbers.length ? "第"+numbers.join("、")+"题" : "题号待核";
      text.push(`<strong class="rp-key-${cls}">${name}　${esc(where)}</strong>`);
      if (missing.length) text.push(`<span>${esc(missing.map(m=>m.label).join("、"))}有作答未定位</span>`);
    }
    if (!text.length) return esc(scan.summary);
    if (unknown) text.push("仅批客观题");
    if (scan.marks.some(m=>m.region.scope==="question")) text.push("大框标出整题范围");
    if (scan.marks.some(m=>m.related)) text.push("部分位置为估计，请核对框附近的作答");
    if (scan.omission?.note) text.push(esc(scan.omission.note));
    return text.join("");
  }

  function open(host,roster,id,archive,context) {
    close();
    const rows=roster.filter(r=>archive ? r.archive_url : r.photo_url);
    let index=rows.findIndex(r=>r.student_id===id);
    if (index<0) return;
    const dialog=document.createElement("dialog");
    dialog.className="rp-viewer";
    dialog.setAttribute("aria-labelledby","rp-viewer-title");
    dialog.innerHTML=`
      <div class="rp-row rp-viewer-bar">
        <button type="button" data-scan="close" autofocus>返回一页表</button>
        <b id="rp-viewer-title"></b><span class="rp-spacer"></span>
        <button type="button" data-rp="student" class="rp-link">个人学情</button>
        <div class="rp-row rp-step">
          <button type="button" data-scan="prev">上一位</button>
          <span class="rp-muted"></span>
          <button type="button" data-scan="next">下一位</button>
        </div>
      </div>
      <div class="rp-row rp-tools">
        <div class="rp-row rp-legend" role="status"></div>
        <div class="rp-row rp-zoom">
          <button type="button" data-scan="out" aria-label="缩小">−</button>
          <output>100%</output>
          <button type="button" data-scan="in" aria-label="放大">＋</button>
          <button type="button" data-scan="fit">适合整页</button>
        </div>
      </div>
      <div class="rp-viewport"></div>`;
    host.append(dialog);
    const find=selector=>dialog.querySelector(selector);
    const control=name=>find(`[data-scan="${name}"]`);
    const viewport=find(".rp-viewport");
    let request,objectURL,zoom=1;
    function release() {
      request?.abort();
      if (objectURL) URL.revokeObjectURL(objectURL);
      objectURL=null;
      viewport.replaceChildren();
    }
    function fit() {
      const sheet=find(".rp-sheet"), img=sheet?.querySelector("img");
      if (!img?.naturalWidth) return;
      const width=Math.min(viewport.clientWidth-20,(viewport.clientHeight-20)*img.naturalWidth/img.naturalHeight);
      sheet.style.width=Math.max(1,width*zoom)+"px";
      find("output").textContent=Math.round(zoom*100)+"%";
      control("out").disabled=zoom<=1;
      control("fit").disabled=zoom===1;
      control("in").disabled=zoom>=4;
    }
    function resize(scale) {
      const x=(viewport.scrollLeft+viewport.clientWidth/2)/viewport.scrollWidth;
      const y=(viewport.scrollTop+viewport.clientHeight/2)/viewport.scrollHeight;
      zoom=Math.min(4,Math.max(1,scale));
      fit();
      viewport.scrollLeft=x*viewport.scrollWidth-viewport.clientWidth/2;
      viewport.scrollTop=y*viewport.scrollHeight-viewport.clientHeight/2;
    }
    const observer=new ResizeObserver(fit);
    observer.observe(viewport);
    active=dialog;
    dialog.addEventListener("close",()=>{
      observer.disconnect();
      release();
      dialog.remove();
      if (active===dialog) active=null;
    },{once:true});

    async function display(i) {
      if (i<0 || i>=rows.length) return;
      release();
      index=i;
      const r=rows[i], archived=archive || r.state==="archived";
      const title=[context.className,context.label(r.student),"第 "+context.page+" 页"].filter(Boolean).join(" · ")+
        (archived?" · 教师已批归档":r.submissions.length>1?" · 首份作业":"");
      find("#rp-viewer-title").textContent=title;
      find('[data-rp="student"]').dataset.v=r.student_id;
      find(".rp-step span").textContent=(i+1)+" / "+rows.length;
      control("prev").disabled=i===0;
      control("next").disabled=i===rows.length-1;
      find(".rp-zoom").hidden=true;
      find(".rp-legend").textContent="正在读取当页作业…";
      request=new AbortController();
      const {signal}=request;
      const opts={signal,cache:"no-store"};
      try {
        // A correction can reassign a photo after the roster loads, or even between these two reads.
        const url=archived?r.archive_url:r.photo_url;
        const detail=await api(url.replace(/\/photo$/,"/scan"),opts);
        if (signal.aborted || !dialog.open) return;
        const graded=!!r.submission_id && !archived;
        if (!detail.photo_revision || detail.class_id!==context.class_id || detail.workbook_id!==context.workbook_id ||
            detail.page!==context.page || detail.student_id!==r.student_id ||
            (graded ? detail.submission_id!==r.submission_id : detail.state!==(archived?"archived":r.state))) {
          find(".rp-legend").textContent="作业归属、页码或状态已变更，请返回一页表刷新。";
          return;
        }
        const scan=graded?detail:null;
        const response=await fetch(url,{...opts,headers:{"X-Report-Revision":detail.photo_revision}});
        if (signal.aborted || !dialog.open) return;
        if (response.status===401) return showLogin();
        if (response.status===412) {
          find(".rp-legend").textContent="作业已变更，请返回一页表刷新。";
          return;
        }
        if (!response.ok) throw new Error("Photo unavailable");
        const blob=await response.blob();
        if (signal.aborted || !dialog.open) return;
        const img=new Image();
        img.alt=title;
        img.src=objectURL=URL.createObjectURL(blob);
        await img.decode();
        if (signal.aborted || !dialog.open) return;
        const sheet=document.createElement("div");
        sheet.className="rp-sheet";
        sheet.append(img);
        if (scan) sheet.insertAdjacentHTML("beforeend",annotations(scan));
        find(".rp-legend").innerHTML=scan ? legend(scan,r.coverage_unknown) : archived ? "教师已批页归档，仅展示原图" : "此页尚无批改结果，仅展示原图";
        find(".rp-zoom").hidden=false;
        viewport.append(sheet);
        zoom=1;
        fit();
        viewport.scrollTo(0,0);
      } catch {
        if (signal.aborted || !dialog.open) return;
        find(".rp-legend").innerHTML='无法读取这份作业，请重试或返回刷新名单。<button type="button" data-scan="retry">重试</button>';
      }
    }
    dialog.addEventListener("click",e=>{
      switch (e.target.closest("[data-scan]")?.dataset.scan) {
        case "close":return close();
        case "prev":return display(index-1);
        case "next":return display(index+1);
        case "retry":return display(index);
        case "out":return resize(zoom-.5);
        case "in":return resize(zoom+.5);
        case "fit":return resize(1);
      }
    });
    dialog.addEventListener("keydown",e=>{
      if (e.altKey || e.ctrlKey || e.metaKey || zoom!==1) return;
      if (e.key==="ArrowLeft" || e.key==="ArrowRight") {
        e.preventDefault();
        display(index+(e.key==="ArrowLeft"?-1:1));
      }
    });
    const outside=e=>{
      const b=dialog.getBoundingClientRect();
      return e.target===dialog && (e.clientX<b.left || e.clientX>b.right || e.clientY<b.top || e.clientY>b.bottom);
    };
    let pressed=false;
    dialog.addEventListener("pointerdown",e=>pressed=e.button===0 && outside(e));
    dialog.addEventListener("click",e=>{if (pressed && outside(e)) close(); pressed=false;});
    dialog.showModal();
    display(index);
  }
  return {open,close};
})();
