"""Conservative geometry selection. Never infer curvature from landscape layout."""
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


class UncertainGeometry(ValueError):
    def __init__(self, reason, *, report=None):
        super().__init__(reason)
        self.report = dict(report or {})


def read_mode(root):
    path = Path(root) / 'page-processing.json'
    mode = json.loads(path.read_text(encoding='utf-8'))['mode'] if path.exists() else 'curved'
    if mode not in ('auto', 'flat', 'curved'):
        raise ValueError('无效的页面处理模式')
    return mode


def inspect_paper(image):
    """Require one complete bright sheet on a dark background; otherwise abstain."""
    rgb = np.asarray(image if image.mode == 'RGB' else image.convert('RGB'))
    scale = min(1., 1200 / max(image.size))
    small = cv2.resize(rgb, None, fx=scale, fy=scale)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(cv2.GaussianBlur(gray, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    h, w = gray.shape
    if not contours or cv2.contourArea(contours[0]) < .35 * w * h:
        raise UncertainGeometry('paper_boundary_uncertain')
    contour = contours[0]
    if len(contours) > 1 and cv2.contourArea(contours[1]) > .05 * w * h:
        raise UncertainGeometry('multiple_papers')
    x, y, bw, bh = cv2.boundingRect(contour)
    if min(x, y, w-x-bw, h-y-bh) < 3:
        raise UncertainGeometry('paper_touches_frame')
    silhouette = np.zeros_like(gray)
    cv2.drawContours(silhouette, [contour], -1, 255, -1)
    # A book-spine notch at BOTH ends plus a persistent darker centre is
    # necessary, not sufficient proof. Unverified shapes never trigger flattening.
    xs = [x + int(bw*f) for f in (.25, .5, .75)]
    edges = [np.flatnonzero(silhouette[:, xx]) for xx in xs]
    top = edges[1][0] - (edges[0][0] + edges[2][0]) / 2
    bottom = (edges[0][-1] + edges[2][-1]) / 2 - edges[1][-1]
    region = gray[y+int(bh*.15):y+int(bh*.85)]
    centre = np.median(region[:, xs[1]-3:xs[1]+4], axis=1)
    shoulders = (np.median(region[:, xs[1]-int(bw*.08):xs[1]-int(bw*.05)], axis=1)
                 + np.median(region[:, xs[1]+int(bw*.05):xs[1]+int(bw*.08)], axis=1))/2
    curved = top > bh*.015 and bottom > bh*.015 and np.mean(shoulders-centre > 18) > .65
    poly = cv2.approxPolyDP(contour, .012 * cv2.arcLength(contour, True), True)
    flat = len(poly) == 4 and cv2.isContourConvex(poly)
    if flat:
        pts = poly[:, 0].astype(np.float32)
        ordered = np.array([pts[np.argmin(pts.sum(1))], pts[np.argmax(pts[:,0]-pts[:,1])],
                            pts[np.argmax(pts.sum(1))], pts[np.argmin(pts[:,0]-pts[:,1])]])
        angles = []
        for i in range(4):
            a, b = ordered[(i-1)%4]-ordered[i], ordered[(i+1)%4]-ordered[i]
            angles.append(abs(float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))))
        flat = max(angles) < .12 and abs(cv2.contourArea(poly)-cv2.contourArea(contour))/cv2.contourArea(contour) < .015
    # Keep a margin around the entire contour; never crop to text or discard marks.
    box = (max(0, int(x/scale)-8), max(0, int(y/scale)-8),
           min(image.width, int((x+bw)/scale)+9), min(image.height, int((y+bh)/scale)+9))
    return dict(flat=bool(flat), curved=bool(curved), box=box,
                spine_top=float(top/bh), spine_bottom=float(bottom/bh))


def split_spread(image, *, diagnostics=None):
    """Split only at a continuous empty gutter; retain every source pixel."""
    if not 1.15 < image.width/image.height < 2.1:
        raise UncertainGeometry('spread_layout_uncertain')
    gray = np.asarray(image.convert('L'))
    # Adaptive foreground catches faint print under uneven illumination.
    ink = cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,51,18)>0
    h,w = gray.shape
    density = ink[int(h*.05):int(h*.95)].mean(axis=0)
    lo,hi = int(w*.40),int(w*.60)
    empty = density[lo:hi] < .001
    intervals = []
    start = None
    for i, value in enumerate(np.r_[empty, False]):
        if value and start is None: start = i
        if not value and start is not None:
            if i-start >= w*.012: intervals.append((lo+start,lo+i))
            start = None
    method='continuous_wide_gutter'
    supported_cuts={}
    if not intervals:
        # A leaning spine can leave a narrow straight clear corridor even though
        # each horizontal region has a broad margin. Require BOTH facts, rather
        # than cutting at the midpoint or allowing a line through handwriting.
        support=np.zeros(w,dtype=np.int16)
        for band in range(10):
            part=ink[int(h*(.05+band*.09)):int(h*(.05+(band+1)*.09))]
            clear=part.mean(axis=0)<.001
            clear[:lo]=False;clear[hi:]=False
            edges=np.flatnonzero(np.diff(np.r_[False,clear,False]))
            for a,b in zip(edges[::2],edges[1::2]):
                if b-a>=w*.012:
                    margin=max(1,int(w*.006))
                    support[a+margin:b-margin]+=1
        edges=np.flatnonzero(np.diff(np.r_[False,empty,False]))
        for a,b in zip(edges[::2],edges[1::2]):
            a,b=lo+int(a),lo+int(b)
            if b-a>=max(6,w*.003):
                candidates=np.arange(a+3,b-2)
                candidates=candidates[support[candidates]>=8]
                if len(candidates):
                    best=max(support[candidates])
                    candidates=candidates[support[candidates]==best]
                    supported_cuts[(a,b)]=int(min(candidates,key=lambda x:abs(x-w/2)))
                    intervals.append((a,b))
        if not intervals:
            return split_at_spine(image, gray, ink, diagnostics)
        method='continuous_clear_gutter_with_band_support'
    a,b = min(intervals, key=lambda p: abs((p[0]+p[1])/2-w/2))
    cut = supported_cuts.get((a,b),(a+b)//2)
    if min(ink[:, :cut].mean(),ink[:,cut:].mean()) < .002:
        raise UncertainGeometry('two_pages_not_confirmed')
    if diagnostics is not None:
        diagnostics.update(method=method,clear_interval=[int(a),int(b)],
                           supporting_bands=int(support[cut]) if method.endswith('band_support') else 10)
    return (image.crop((0,0,cut,h)),image.crop((cut,0,w,h))), cut


def split_at_spine(image, gray, ink, diagnostics):
    """Recover a tilted physical fold only when its two adjacent margins are clear."""
    h,w=gray.shape
    scale=min(1.,1400/max(w,h))
    small=cv2.resize(gray,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    sh,sw=small.shape
    left,right=int(.40*sw),int(.60*sw)
    strip=cv2.GaussianBlur(small[:,left:right],(3,3),0)
    yy=np.arange(sh)
    # The dark surround and bright sheet distinguish this camera view from a
    # blank column or a printed rule on an already tightly cropped page.
    paper=strip>100
    if (paper[int(.5*sh)].mean()<.8 or min((~paper[:int(.12*sh)]).mean(axis=1).max(),
                                            (~paper[int(.88*sh):]).mean(axis=1).max())<.5):
        raise UncertainGeometry('gutter_uncertain')
    grad=np.abs(cv2.Sobel(strip,cv2.CV_32F,1,0,ksize=3))
    lines=cv2.HoughLinesP((grad>18).astype('uint8')*255,1,np.pi/360,
                          threshold=max(30,sh//12),minLineLength=sh*.20,maxLineGap=sh*.025)
    if lines is None:
        raise UncertainGeometry('gutter_uncertain')
    best=None
    for x1,y1,x2,y2 in lines[:,0]:
        if abs(y2-y1)<.2*sh:
            continue
        slope=(x2-x1)/(y2-y1)
        if abs(slope)>.13:
            continue
        x=x1+slope*(yy-y1)
        if min(x)<4 or max(x)>=right-left-4:
            continue
        ix=np.rint(x).astype(int)
        strength=np.maximum.reduce([grad[yy,ix+shift] for shift in range(-2,3)])
        bands=np.array_split(strength[int(.09*sh):int(.91*sh)],10)
        support=sum(np.mean(b>16)>.55 for b in bands)
        if support<8:
            continue
        score=(support,float(np.median(strength[int(.09*sh):int(.91*sh)])))
        if best is None or score>best[0]:
            best=(score,(left+x[0])/scale,(left+x[-1])/scale)
    if best is None:
        raise UncertainGeometry('gutter_uncertain')
    score,top,bottom=best
    cuts=np.rint(np.linspace(top,bottom,h)).astype(int)
    ys=np.arange(int(.05*h),int(.95*h))
    gap=max(7,round(.004*w))
    # Look outside the fold shadow. A stroke or printed line crossing the
    # proposed cut must not be severed, even if it only occupies one band.
    def flank(sign):
        return np.logical_or.reduce([ink[ys,cuts[ys]+sign*offset] for offset in range(gap,2*gap+1)])
    a,b=flank(-1),flank(1)
    strong_spine = score[0] >= 10 and score[1] >= 55.0
    if strong_spine:
        # Full-height physical spine confirmed with dark top/bottom surround:
        # allow printed margin checkboxes/shading on one side while still blocking
        # dense content or strokes crossing both flanks.
        if min(a.mean(),b.mean())>.08 or max(a.mean(),b.mean())>.35 or (a & b).mean()>.05:
            raise UncertainGeometry('gutter_uncertain')
    elif max(a.mean(),b.mean())>.045 or np.any(a & b):
        raise UncertainGeometry('gutter_uncertain')
    from PIL import ImageDraw
    mid=int(cuts[h//2])
    box1=(0,0,int(cuts.max())+1,h);box2=(int(cuts.min()),0,w,h)
    pages=[]
    for index,box in enumerate((box1,box2)):
        page=image.crop(box);xoff=box[0]
        # Fill exactly the pixels assigned to the other page. Both crops retain
        # the source pixel grid, so their documented offsets invert the cut.
        draw=ImageDraw.Draw(page)
        for y,cut in enumerate(cuts):
            edge=int(cut)-xoff
            if index==0 and edge<page.width:draw.line((edge,y,page.width-1,y),fill='white')
            if index==1 and edge>0:draw.line((0,y,edge-1,y),fill='white')
        pages.append(page)
    if diagnostics is not None:
        diagnostics.update(method='physical_sloping_spine',supporting_bands=int(score[0]),
                           line_endpoints=[[float(top),0],[float(bottom),h-1]],crop_boxes=[list(box1),list(box2)])
    return tuple(pages),mid


def validate_flattened(original, candidate):
    """Reject outputs losing original features or introducing large shear."""
    orb = cv2.ORB_create(nfeatures=2500)
    def features(im):
        im = im.copy(); im.thumbnail((1400,1400))
        gray = np.asarray(im.convert('L'))
        return orb.detectAndCompute(gray,None), im.size
    (ka,da),sa = features(original)
    (kb,db),sb = features(candidate)
    if da is None or db is None: return False
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da,db,k=2)
    good = [p[0] for p in pairs if len(p)==2 and p[0].distance < .7*p[1].distance]
    if len(good)<50:return False
    a = np.float32([ka[m.queryIdx].pt for m in good])/np.array(sa)
    b = np.float32([kb[m.trainIdx].pt for m in good])/np.array(sb)
    matrix, inliers = cv2.estimateAffine2D(a,b,ransacReprojThreshold=.015)
    if matrix is None or inliers.mean()<.65:return False
    aa = a[inliers.ravel().astype(bool)]
    if np.ptp(aa[:,0])<.65 or np.ptp(aa[:,1])<.65:return False
    linear=matrix[:,:2]
    shear=abs(np.dot(linear[:,0],linear[:,1])/(np.linalg.norm(linear[:,0])*np.linalg.norm(linear[:,1])))
    return bool(shear<.10 and .65 < np.linalg.det(linear) < 1.5)


def process_original(original, mode, flatten=None):
    evidence = inspect_paper(original)
    report = dict(version='conservative-pages-v1', mode=mode, evidence=evidence)
    base = original.crop(evidence['box'])
    if mode == 'curved' or (mode == 'auto' and evidence['curved']):
        try:
            candidate = flatten() if flatten else None
            if candidate is None or not validate_flattened(base,candidate):
                raise UncertainGeometry('flattened_geometry_rejected')
            split_evidence={}
            pages,cut=split_spread(candidate,diagnostics=split_evidence)
            report.update(selected='curved',split_x=cut,split_evidence=split_evidence)
            return pages,report
        except Exception as exc:
            report['fallback'] = type(exc).__name__
            reason = str(exc)
            report['fallback_reason'] = reason if isinstance(exc, UncertainGeometry) and reason in (
                'flattened_geometry_rejected', 'unexpected_flattened_outputs', 'flatten_source_missing',
                'spread_layout_uncertain', 'gutter_uncertain', 'two_pages_not_confirmed',
            ) else 'flatten_processing_failed'
    elif mode == 'auto' and not evidence['flat']:
        raise UncertainGeometry('paper_shape_uncertain', report=report)
    # Cropping only: no nonlinear warp, rotation, stretch or content removal.
    try:
        split_evidence={}
        pages,cut = split_spread(base,diagnostics=split_evidence)
    except UncertainGeometry as exc:
        # Retain the first flattening failure as well as the final split failure.
        raise UncertainGeometry(str(exc), report=report) from exc
    report.update(selected='conservative',split_x=cut,split_evidence=split_evidence)
    return pages,report


def encode_page_image(image):
    """Capacity-encode one page after it has been split at full resolution.

    The returned provenance compares the pre-limit page with the stored JPEG.
    split coordinates stay in the pre-encode image; use the recorded sizes to scale.
    """
    from cat_images import encode, provenance
    out = io.BytesIO()
    image.convert('RGB').save(out, format='JPEG', quality=90, optimize=True, subsampling=0)
    raw = out.getvalue()
    stored = encode(raw, force_jpeg=True)
    info = provenance(raw, stored)
    info['resized'] = (info['source']['width'], info['source']['height']) != (
        info['stored']['width'], info['stored']['height'])
    return stored, info


def jpeg(image):
    return encode_page_image(image)[0]


def pages_from_frame(raw, mode, flatten=None):
    """Split the oriented full frame first, then encode each page on its own."""
    with Image.open(io.BytesIO(raw)) as image:
        image.load()
        oriented = ImageOps.exif_transpose(image)
        frame_size = oriented.size
    pages, report = process_original(oriented, mode, flatten)
    stored, relations = [], []
    for page in pages:
        data, info = encode_page_image(page)
        stored.append(data)
        relations.append(info)
    report = dict(report)
    report['capacity'] = dict(
        coordinate_space='oriented-full-frame-before-capacity-encode',
        frame_width=frame_size[0], frame_height=frame_size[1], pages=relations)
    return stored, report
