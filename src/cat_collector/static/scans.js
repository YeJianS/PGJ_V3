/* Geometry is separate from the source image; no answer or model notes are rendered. */
window.StudentScan=(()=>{
 const svgNS='http://www.w3.org/2000/svg';
 function node(tag,text,parent){const e=document.createElement(tag);if(text!==null)e.textContent=text;if(parent)parent.append(e);return e}
 function open(result,student,pageNumber,archivePhotoUrl){
  const d=node('dialog',null,document.body);d.className='rg-dialog scan-dialog';
  ResultGrid.dismissOnBackdrop(d);
  const top=node('div',null,d);top.className='scan-controls';const title=node('h2','',top);
  const setTitle=page=>{title.textContent=(page?'第 '+page+' 页 · ':'')+student.number+' '+student.name};
  setTitle(result.page||pageNumber);
  const close=node('button','返回',top);close.onclick=()=>d.close();
  const zoomLabel=node('label','图片大小 ',top);const zoom=node('input',null,zoomLabel);zoom.type='range';zoom.min=30;zoom.max=100;zoom.step=5;zoom.value=45;zoom.setAttribute('aria-label','图片大小');
  const zoomValue=node('output','45%',zoomLabel);
  const connection=node('p','正在读取扫描图…',d),fallback=node('p','',d);fallback.className='scan-unlocated';
  fallback.textContent=[...(result.incorrect_questions||[]),...(result.review_questions||[])].join('、');
  const viewport=node('div',null,d);viewport.className='scan-viewport';const stage=node('div',null,viewport);stage.className='scan-stage';d.style.setProperty('--scan-scale',zoom.value/100);
  const image=node('img',null,stage);image.alt='本页作业扫描图';image.draggable=false;
  const overlay=document.createElementNS(svgNS,'svg');overlay.setAttribute('viewBox','0 0 1 1');overlay.setAttribute('preserveAspectRatio','none');overlay.setAttribute('aria-label','作业初批标记');stage.append(overlay);
  let dragWidth=0;
  function resize(){
   zoomValue.textContent=zoom.value+'%';
   if(dragWidth)stage.style.width=(100*zoom.value/dragWidth)+'%';
   else{stage.style.width='100%';d.style.setProperty('--scan-scale',zoom.value/100)}
  }
  // Keep the range under the pointer as the photo zooms. Fit the dialog and
  // recenter it once the gesture ends; keyboard changes resize immediately.
  zoom.onpointerdown=e=>{dragWidth=Number(zoom.value);zoom.setPointerCapture(e.pointerId)};
  zoom.onlostpointercapture=()=>{dragWidth=0;resize()};
  zoom.oninput=resize;
  let busy=false,hash=null;
  if(result.archived){
   connection.textContent='教师已批，照片已落库';
   fallback.remove();overlay.remove();
   image.onerror=()=>{connection.textContent='落库照片读取失败，请检查连接后重试';viewport.hidden=true};
   image.src=archivePhotoUrl||'/api/scans/'+encodeURIComponent(result.submission_id)+'/photo';
   d.onclose=()=>{image.removeAttribute('src');d.remove()};d.showModal();return;
  }
  async function refresh(){if(busy||!d.open)return;busy=true;try{
   const response=await fetch('/api/scans/'+encodeURIComponent(result.submission_id),{cache:'no-store'});const data=await response.json();if(!response.ok)throw Error(data.detail||'扫描图暂时不可用');
   if(!d.open)return;setTitle(data.page||result.page||pageNumber);connection.textContent=data.source==='teacher_marked_archive'?data.summary:'';
   const related=[...new Set((data.marks||[]).filter(m=>m.related).map(m=>m.label))];
   const omission=data.omission?.note||result.omission?.note||(result.grade==='已批全对'?'本页还有未批的题目':'');
   connection.textContent=[connection.textContent,omission,...related].filter(Boolean).join('；');
   const missing=[...new Set((data.unlocated||[]).map(m=>m.label+(m.verdict==='incorrect'?'（有错）':'（待定）')))];fallback.textContent=missing.length?'以下题目暂未可靠定位，请按题号查看：'+missing.join('、'):'';
   overlay.replaceChildren();for(const mark of data.marks||[]){const r=mark.region;const shape=document.createElementNS(svgNS,'rect');
    for(const [key,value]of Object.entries({x:r.x,y:r.y,width:r.width,height:r.height}))shape.setAttribute(key,String(value));
    shape.setAttribute('fill','none');shape.setAttribute('stroke',mark.verdict==='incorrect'?'#e02020':'#c87900');shape.setAttribute('stroke-width','3');shape.setAttribute('vector-effect','non-scaling-stroke');if(mark.verdict==='review')shape.setAttribute('stroke-dasharray','8 5');
    const title=document.createElementNS(svgNS,'title');title.textContent=mark.label+(r.scope==='question'?'（整题范围）':'（作答区域）');shape.append(title);overlay.append(shape);
   }
   if(hash!==data.photo_sha256){hash=data.photo_sha256;image.src='/api/scans/'+encodeURIComponent(result.submission_id)+'/photo?v='+encodeURIComponent(hash)}
   viewport.hidden=false;
  }catch(e){if(d.open){connection.textContent=e.message;viewport.hidden=true}}finally{busy=false}}
  image.onerror=()=>{connection.textContent='扫描图读取失败，请检查数据端连接后重试';viewport.hidden=true;hash=null};
  const timer=setInterval(refresh,5000);d.onclose=()=>{clearInterval(timer);image.removeAttribute('src');d.remove()};d.showModal();refresh();
 }
 function openTeacherArchive(result,student,page){
  const path=result.candidate?'/api/v2/results/':'/api/grading/';
  open(result,student,page,path+encodeURIComponent(result.submission_id)+'/photo');
 }
 return {open,openTeacherArchive};
})();
