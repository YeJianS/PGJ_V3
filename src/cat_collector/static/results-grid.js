/* Shared roster presentation: allowlisted feedback only; no HTML from records. */
window.ResultGrid=(()=>{
 const mounted=new WeakMap();
 function dismissOnBackdrop(dialog, canClose = () => true){let pressed=false;const outside=e=>{const r=dialog.getBoundingClientRect();return e.target===dialog&&(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)};dialog.addEventListener('pointerdown',e=>{pressed=e.button===0&&outside(e)});dialog.addEventListener('pointercancel',()=>pressed=false);dialog.addEventListener('click',e=>{if(pressed&&outside(e)&&canClose())dialog.close();pressed=false})}
 function node(tag,text,parent,cls){const e=document.createElement(tag);if(text!==null)e.textContent=text;if(cls)e.className=cls;if(parent)parent.append(e);return e}
 function cellContent(cell,label,action,title){
  if(!action){cell.textContent=label;return}
  const button=node('button',label,cell,'rg-cell-button');
  button.type='button';button.title=title;button.onclick=action;
 }
 function columns(host){return host.clientWidth>=1000?3:host.clientWidth>=650?2:1}
 function paint(host,options){
  const students=[...options.students].sort((a,b)=>a.number.localeCompare(b.number,'zh-CN',{numeric:true}));
  const results=new Map((options.results||[]).map(r=>[r.student_id,r]));
  const groups=columns(host);const count=Math.ceil(students.length/groups);host.replaceChildren();host.classList.add('result-grid');host.style.setProperty('--rg-groups',groups);
  for(let g=0;g<groups;g++){
   const subset=students.slice(g*count,(g+1)*count);if(!subset.length)continue;
   const table=node('table',null,host,'rg-table');table.setAttribute('aria-label','班级结果第'+(g+1)+'组');
   const colgroup=node('colgroup',null,table);for(const width of (options.selectable?['5%','13%','20%','45%','17%']:['14%','22%','47%','17%']))node('col',null,colgroup).style.width=width;
   const head=node('tr',null,node('thead',null,table));if(options.selectable){const cell=node('th',null,head);const all=node('input',null,cell);all.type='checkbox';all.setAttribute('aria-label','全选本页学生');const eligible=students.filter(s=>results.has(s.id));all.checked=eligible.length>0&&eligible.every(s=>options.selected.has(s.id));all.indeterminate=!all.checked&&eligible.some(s=>options.selected.has(s.id));all.onchange=()=>{for(const s of eligible){if(all.checked)options.selected.add(s.id);else options.selected.delete(s.id)}options.onSelection();paint(host,options)}}for(const label of ['学号','姓名','批改结果','落库'])node('th',label,head);
   const body=node('tbody',null,table);
   for(const student of subset){
    const result=results.get(student.id);const row=node('tr',null,body);row.dataset.student=student.id;
    row.dataset.state=result?.state||'not_submitted';
    const first=result?.first_scan, archive=result?.archive_scan;
    const openFirst=first?.submission_id?()=>options.onOpen(first,student):null;
    const openArchive=archive?.submission_id?()=>options.onOpen(archive,student):null;
    const studentOpen=options.studentView&&(openFirst||openArchive);
    if(studentOpen){row.onclick=e=>{if(!e.target.closest('button'))studentOpen()};row.style.cursor='pointer'}
    if(options.highlight?.has(student.id))row.classList.add('rg-highlight');if(options.selectable){const cell=node('td',null,row);const select=node('input',null,cell);select.type='checkbox';select.setAttribute('aria-label','选择'+student.number+' '+student.name);select.disabled=!result;select.checked=options.selected.has(student.id);select.onchange=()=>{if(select.checked)options.selected.add(student.id);else options.selected.delete(student.id);options.onSelection();paint(host,options)}}
    node('td',student.number,row,'rg-number');
    cellContent(node('td',null,row,'rg-name'),student.name,studentOpen,openFirst?'查看首批图':'查看落库图');
    const gradeCell=node('td',null,row,'rg-wrong');
    const grade=first?.grade||'—';
    if(grade.startsWith('错'))gradeCell.classList.add('rg-incorrect');
    if(grade==='待定')gradeCell.classList.add('rg-pending');
    cellContent(gradeCell,grade,!options.studentView&&openFirst,'查看首批图');
    const omission=first?.omission?.short||(grade==='已批全对'?'部分未批':'');
    if(omission){
     const parent=gradeCell.querySelector('button')||gradeCell;
     node('span',omission,parent,'rg-omission');
     parent.title=grade+'，'+(first.omission?.note||omission)+'，点击查看首批图';
     gradeCell.classList.add('rg-partial');
    }
    cellContent(node('td',null,row,'rg-review'),openArchive?'是':'否',!options.studentView&&openArchive,'查看落库图');
   }
  }
  if(!students.length)node('p','班级名单为空',host);
  const entry=mounted.get(host);if(entry)entry.groups=groups;
 }
 function render(host,options){let entry=mounted.get(host);if(!entry){entry={options,groups:0};mounted.set(host,entry);entry.observer=new ResizeObserver(()=>{if(columns(host)!==entry.groups)paint(host,entry.options)});entry.observer.observe(host)}entry.options=options;paint(host,options)}
 function dispose(host){const entry=mounted.get(host);if(entry){entry.observer.disconnect();mounted.delete(host)}}
 return {render,dispose,dismissOnBackdrop};
})();
