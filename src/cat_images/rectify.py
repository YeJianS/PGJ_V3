"""Conservative geometry correction for newly selected blank originals only."""
import io
import math

from PIL import Image
from . import ImagePolicyError, encode_raster, provenance

POLICY = 'new-blank-paper-and-lines-v1'


def _line_angle(gray, cv2, np):
    """Require agreement across several separated rows; drawings alone are weak evidence."""
    h,w=gray.shape
    ink=(gray<150).astype(np.uint8)*255
    margin=max(2,round(min(w,h)*.035))
    ink[:margin]=0;ink[-margin:]=0;ink[:,:margin]=0;ink[:,-margin:]=0
    connected=cv2.morphologyEx(ink,cv2.MORPH_CLOSE,np.ones((1,max(9,round(w*.045))),np.uint8))
    contours,_=cv2.findContours(connected,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    rows=[]
    for contour in contours:
        rect=cv2.minAreaRect(contour);a,b=rect[1]
        if min(a,b)<3 or max(a,b)<w*.18 or max(a,b)/min(a,b)<5 or min(a,b)>h*.045:continue
        points=cv2.boxPoints(rect);edges=np.roll(points,-1,axis=0)-points
        edge=max(edges,key=lambda e:float(np.dot(e,e)))
        angle=math.degrees(math.atan2(float(edge[1]),float(edge[0])))
        angle=(angle+90)%180-90
        if abs(angle)<=8:rows.append((angle,float(rect[0][1])))
    # Multiple equation fragments on one line are one piece of angular evidence.
    grouped=[]
    for angle,y in sorted(rows,key=lambda row:row[1]):
        if grouped and abs(y-float(np.median([r[1] for r in grouped[-1]])))<h*.018:
            grouped[-1].append((angle,y))
        else:grouped.append([(angle,y)])
    rows=[(float(np.median([a for a,_ in group])),float(np.median([y for _,y in group]))) for group in grouped]
    if len(rows)<5:return None
    angle=float(np.median([a for a,_ in rows]));support=[(a,y) for a,y in rows if abs(a-angle)<=.45]
    if len(support)<5 or len(support)<.75*len(rows) or max(y for _,y in support)-min(y for _,y in support)<h*.4:
        return None
    return dict(angle_degrees=angle,support_rows=len(support),candidate_rows=len(rows))


def _paper_quad(gray, cv2, np):
    """Four visible paper edges against a darker surround; internal tables do not qualify."""
    h,w=gray.shape
    mask=(cv2.GaussianBlur(gray,(5,5),0)>185).astype(np.uint8)*255
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours,key=cv2.contourArea,reverse=True)[:3]:
        if cv2.contourArea(contour)<.70*w*h:continue
        quad=cv2.approxPolyDP(contour,.015*cv2.arcLength(contour,True),True)
        if len(quad)!=4 or not cv2.isContourConvex(quad):continue
        points=quad[:,0,:].astype(np.float32)
        if any(x<3 or y<3 or x>w-4 or y>h-4 for x,y in points):continue
        sums=points.sum(axis=1);diff=points[:,1]-points[:,0]
        ordered=np.array([points[np.argmin(sums)],points[np.argmin(diff)],
                          points[np.argmax(sums)],points[np.argmax(diff)]],np.float32)
        if len({tuple(p) for p in ordered})!=4:continue
        inside=np.zeros_like(mask);cv2.fillConvexPoly(inside,quad,255)
        outside=cv2.dilate(inside,np.ones((7,7),np.uint8))==0
        if not outside.any() or float(np.median(gray[outside]))>140:continue
        if float(np.median(gray[inside>0]))-float(np.median(gray[outside]))<50:continue
        sides=[float(np.linalg.norm(ordered[(i+1)%4]-ordered[i])) for i in range(4)]
        if min(sides[0],sides[2])/max(sides[0],sides[2])<.8 or min(sides[1],sides[3])/max(sides[1],sides[3])<.8:continue
        return ordered
    return None


def rectify_blank(raw):
    """Return bytes and explicit source-to-output mapping, or unchanged bytes with a reason."""
    note=dict(policy=POLICY,applied=False)
    try:
        import cv2
        import numpy as np
    except ImportError:
        return raw,dict(note,reason='vision_dependency_unavailable')
    with Image.open(io.BytesIO(raw)) as image:
        if image.getexif().get(274,1)!=1:return raw,dict(note,reason='orientation_not_normalized')
        rgb=np.array(image.convert('RGB'))
    h,w=rgb.shape[:2]
    if min(w,h)<300:return raw,dict(note,reason='too_small_for_geometry')
    scale=min(1.,1200/max(w,h));small=cv2.resize(rgb,(round(w*scale),round(h*scale)))
    gray=cv2.cvtColor(small,cv2.COLOR_RGB2GRAY)
    quad=_paper_quad(gray,cv2,np);matrix=np.eye(3);size=(w,h);methods=[]
    if quad is not None:
        quad=quad/np.array([small.shape[1]/w,small.shape[0]/h],np.float32)
        out_w=math.ceil(max(np.linalg.norm(quad[1]-quad[0]),np.linalg.norm(quad[2]-quad[3])))
        out_h=math.ceil(max(np.linalg.norm(quad[3]-quad[0]),np.linalg.norm(quad[2]-quad[1])))
        target=np.array([[0,0],[out_w-1,0],[out_w-1,out_h-1],[0,out_h-1]],np.float32)
        candidate=cv2.getPerspectiveTransform(quad.astype(np.float32),target)
        warped=cv2.warpPerspective(rgb,candidate,(out_w,out_h),borderValue=(255,255,255))
        probe=cv2.resize(warped,(max(1,round(out_w*scale)),max(1,round(out_h*scale))))
        evidence=_line_angle(cv2.cvtColor(probe,cv2.COLOR_RGB2GRAY),cv2,np)
        if evidence is not None and abs(evidence['angle_degrees'])<=3:
            rgb=warped;matrix=candidate;size=(out_w,out_h);methods.append('paper_quadrilateral')
            gray=cv2.cvtColor(probe,cv2.COLOR_RGB2GRAY)
            note['paper_corners']=quad.tolist()
    evidence=_line_angle(gray,cv2,np)
    if evidence is not None and .3<=abs(evidence['angle_degrees'])<=6:
        angle=evidence['angle_degrees'];cw,ch=size
        rotate=np.vstack([cv2.getRotationMatrix2D((cw/2,ch/2),angle,1.),[0.,0.,1.]])
        corners=np.array([[0,0,1],[cw,0,1],[cw,ch,1],[0,ch,1]],float)@rotate.T
        low=corners[:,:2].min(axis=0);high=corners[:,:2].max(axis=0)
        rotate[:2,2]-=low
        size=tuple(math.ceil(v) for v in high-low)
        rgb=cv2.warpPerspective(rgb,rotate,size,borderValue=(255,255,255))
        matrix=rotate@matrix;methods.append('printed_row_rotation')
    if not methods:return raw,dict(note,reason='insufficient_geometry_or_already_upright',line_evidence=evidence)
    # Verify the resulting text rows before accepting a geometric change.
    ratio=min(1.,1200/max(size));probe=cv2.resize(rgb,tuple(round(v*ratio) for v in size))
    checked=_line_angle(cv2.cvtColor(probe,cv2.COLOR_RGB2GRAY),cv2,np)
    if checked is None or abs(checked['angle_degrees'])>.35:
        return raw,dict(note,reason='corrected_rows_not_verified',line_evidence=checked)
    try:stored=encode_raster(Image.fromarray(rgb))
    except ImagePolicyError:return raw,dict(note,reason='corrected_image_capacity_failed')
    relation=provenance(raw,stored)
    relation['transform']='explicit-projective-matrix'
    relation['cropped']='paper_quadrilateral' in methods
    sx=relation['stored']['width']/size[0];sy=relation['stored']['height']/size[1]
    matrix=np.diag([sx,sy,1.])@matrix
    return stored,dict(note,applied=True,methods=methods,source_to_stored=matrix.reshape(-1).tolist(),
                       image_relation=relation,line_evidence=evidence,verified_rows=checked,
                       review_confirmed=False)
