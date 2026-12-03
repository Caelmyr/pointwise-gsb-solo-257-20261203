"""Render quantitative rasters and serialize masks beside their underlying coordinates."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO, StringIO
import csv
from pathlib import PurePosixPath

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .native import npy_bytes, package, stable_json
from .values import InputError, finite_or_none, integer, option, percentiles, range_pair


PALETTES={
    'blue':((13,20,37),(24,38,68),(36,82,121),(44,139,162),(130,194,198),(239,252,239)),
    'spectrum':((17,16,39),(61,33,99),(104,53,144),(195,78,151),(244,150,112),(251,240,160)),
    'balance':((16,58,100),(40,113,154),(109,176,184),(27,32,51),(166,96,79),(251,175,104),(255,224,153)),
    'phase':((55,15,87),(71,80,148),(21,140,151),(109,194,179),(238,220,130),(231,117,80),(123,44,99),(55,15,87)),
    'gray':((7,15,22),(243,245,249)),
}
STATUS=((26,31,46),(84,156,203),(241,156,92),(122,208,171),(220,91,141),(173,140,223))
HOLES=((28,38,53),(42,53,69))
EXTRA_ALLOWED=('source','raster','trace','profile','spectrum','comparison','status')


@dataclass(frozen=True)
class Axis:
    name: str
    unit: str
    values: np.ndarray

    def metadata(self):
        endpoints=[float(self.values[0]),float(self.values[-1])]
        bounds=[float(np.min(self.values)),float(np.max(self.values))]
        return {'name':self.name,'unit':self.unit,'start_and_stop':endpoints,'bounds':bounds,'samples':int(self.values.size)}


def axis(name,unit,values):
    actual=np.asarray(values,dtype=np.float64)
    if actual.ndim!=1 or not actual.size or not np.isfinite(actual).all():
        raise InputError('A result layer requires finite coordinates for each original row and column.')
    return Axis(name,unit,actual)


def index_axis(name,count,unit='index'):
    return axis(name,unit,np.arange(count,dtype=float))


@dataclass(frozen=True)
class Layer:
    id: str
    title: str
    units: str
    value: np.ndarray
    valid: np.ndarray
    x: Axis
    y: Axis
    display: str
    extent: tuple
    description: str
    type: str

    def spec(self):
        visible=self.value[self.valid]
        result={'qualified_pixels':int(visible.size),'total_pixels':int(self.value.size),
                'lowest':float(visible.min()) if visible.size else None,
                'highest':float(visible.max()) if visible.size else None,'median':float(np.median(visible)) if visible.size else None,
                'p05_p50_p95':percentiles(visible)}
        return {'id':self.id,'title':self.title,'unit':self.units,'shape':list(self.value.shape),'display':self.display,
                'display_range':list(self.extent),'description':self.description,'axis_x':self.x.metadata(),'axis_y':self.y.metadata(),
                'type':self.type,'statistics':result}

    def raw(self):
        return {'numeric.npy':npy_bytes(self.value),'mask.npy':npy_bytes(self.valid),
                'axis-x.npy':npy_bytes(self.x.values),'axis-y.npy':npy_bytes(self.y.values)}

    def point(self,row,col):
        r=integer(row,'Native layer row',0,self.value.shape[0]-1)
        c=integer(col,'Native layer column',0,self.value.shape[1]-1)
        return {'layer_id':self.id,'row':r,'column':c,'x':float(self.x.values[c]),'y':float(self.y.values[r]),
                'qualified':bool(self.valid[r,c]),'value':finite_or_none(self.value[r,c]) if self.valid[r,c] else None,
                'unit':self.units,'axis_x':self.x.metadata(),'axis_y':self.y.metadata()}


def _read_extent(value,valid,display,requested):
    if requested is not None:
        lo,hi=requested
        if not np.isfinite((lo,hi)).all() or lo>=hi:
            raise InputError('The requested display bounds must be finite and increasing.')
        return float(lo),float(hi)
    if display=='phase':
        return -np.pi,np.pi
    if display=='status':
        return 0.,float(len(STATUS)-1)
    selected=value[valid]
    if not selected.size:
        return (-1.,1.) if display=='balance' else (0.,1.)
    if display=='balance':
        bound=max(float(np.percentile(np.abs(selected),97)),1e-12)
        return -bound,bound
    lo,hi=np.percentile(selected,[2,98.5])
    if lo==hi:
        radius=max(abs(lo)*.1,1e-12)
        return float(lo-radius),float(hi+radius)
    return float(lo),float(hi)


def raster(identity,title,units,value,valid,x,y,display='blue',extent=None,description='',layer_type='raster'):
    data=np.asarray(value)
    mask=np.asarray(valid,dtype=bool)
    if data.ndim!=2 or mask.shape!=data.shape or data.shape!=(y.values.size,x.values.size):
        raise InputError('A result layer must share its recorded axes and original support shape.')
    if data.dtype.kind not in 'fui':
        raise InputError('A result layer must contain real numbers.')
    style=option(display,'Palette',(*PALETTES,'status'))
    role=option(layer_type,'Raster or profile role',EXTRA_ALLOWED)
    mask=mask & np.isfinite(data)
    return Layer(identity,title,units,data,mask,x,y,style,_read_extent(data,mask,style,extent),description,role)


def _lookup(palette):
    colors=np.asarray(palette,dtype=float)
    steps=np.arange(len(colors))
    demanded=np.linspace(0,len(colors)-1,256)
    return np.rint(np.column_stack([np.interp(demanded,steps,colors[:,i]) for i in range(3)])).astype(np.uint8)


def _raster_rgb(layer):
    current=layer.value
    mask=layer.valid
    if layer.display=='status':
        neutral=np.where(mask,current,0)
        lookup=np.asarray(STATUS,np.uint8)
        image=lookup[np.clip(np.rint(neutral).astype(np.int16),0,len(lookup)-1)]
    else:
        lower,upper=layer.extent
        linear=np.clip((np.where(mask,current,lower).astype(float)-lower)/(upper-lower),0,1)
        image=_lookup(PALETTES[layer.display])[np.rint(linear*255).astype(np.uint8)]
    h,w=current.shape
    shade=np.asarray(HOLES,np.uint8)
    a=(np.arange(h)//3)[:,None]
    b=(np.arange(w)//3)[None,:]
    image[~mask]=shade[((a+b)%2)[~mask]]
    return image


def _encode_png(img):
    stream=BytesIO()
    img.save(stream,format='PNG',optimize=False,compress_level=5)
    return stream.getvalue()


def raster_png(layer):
    return _encode_png(Image.fromarray(_raster_rgb(layer),'RGB'))


def mask_png(layer):
    raw=np.where(layer.valid,255,0).astype(np.uint8)
    return _encode_png(Image.fromarray(raw,'L'))


def _mark_ticks(draw,left,top,w,h,xaxis,yaxis,font):
    for fraction in np.linspace(0.,1.,5):
        ix=int(round(fraction*(len(xaxis.values)-1)))
        iy=int(round(fraction*(len(yaxis.values)-1)))
        horizontal=left+round(fraction*w)
        vertical=top+round(fraction*h)
        draw.line((horizontal,top+h,horizontal,top+h+5),fill='#8498b3')
        text=f'{xaxis.values[ix]:.4g}'
        draw.text((horizontal,top+h+9),text,font=font,fill='#b9c8dd',anchor='mt')
        draw.line((left-5,vertical,left,vertical),fill='#8498b3')
        text=f'{yaxis.values[iy]:.4g}'
        draw.text((left-10,vertical),text,font=font,fill='#b9c8dd',anchor='rm')


def _legend(draw,left,top,height,layer,font):
    if layer.display=='status':
        for idx,color in enumerate(STATUS):
            y=top+idx*25
            draw.rectangle((left,y,left+14,y+13),fill=color)
            draw.text((left+21,y),f'Class {idx}',font=font,fill='#b9c8dd')
        return
    table=_lookup(PALETTES[layer.display])
    for row in range(height):
        shade=tuple(int(one) for one in table[255-min(255,int(255*row/max(height-1,1)))])
        draw.line((left,top+row,left+12,top+row),fill=shade)
    low,high=layer.extent
    draw.text((left+19,top),f'{high:.4g}',font=font,fill='#afc0d5')
    draw.text((left+19,top+height-9),f'{low:.4g}',font=font,fill='#afc0d5')
    if layer.units:
        draw.text((left,top+height+11),layer.units,font=font,fill='#afc0d5')


def chart_png(layer,settings):
    w=integer(settings.get('width',1024),'Chart width in pixels',640,1800)
    h=integer(settings.get('height',640),'Chart height in pixels',400,1200)
    left,right,top,bottom=78,118,89,78
    graph_w,graph_h=w-left-right,h-top-bottom
    bg=Image.new('RGB',(w,h),'#101929')
    draw=ImageDraw.Draw(bg)
    large,small=ImageFont.load_default(size=22),ImageFont.load_default(size=12)
    draw.text((26,21),layer.title,font=large,fill='#edf3fa')
    draw.text((26,52),f'{layer.value.shape[1]} columns × {layer.value.shape[0]} rows · {int(layer.valid.sum()):,} supported',
              font=small,fill='#a2b8d3')
    bitmap=Image.fromarray(_raster_rgb(layer),'RGB').resize((graph_w,graph_h),Image.Resampling.NEAREST)
    bg.paste(bitmap,(left,top))
    draw.rectangle((left,top,left+graph_w,top+graph_h),outline='#718ba7')
    _mark_ticks(draw,left,top,graph_w,graph_h,layer.x,layer.y,small)
    _legend(draw,left+graph_w+14,top,graph_h,layer,small)
    name=f'{layer.x.name} ({layer.x.unit})' if layer.x.unit else layer.x.name
    draw.text((left+graph_w//2,h-31),name,font=small,fill='#b9c8dd',anchor='mm')
    name=f'{layer.y.name} ({layer.y.unit})' if layer.y.unit else layer.y.name
    draw.text((left,top-12),name,font=small,fill='#b9c8dd',anchor='lb')
    return _encode_png(bg)


def numerics_csv(layer,selection=None):
    h,w=layer.value.shape
    if selection is None:
        top,bottom,left,right=0,h,0,w
    else:
        if not isinstance(selection,list) or len(selection)!=4:
            raise InputError('CSV rectangle needs [first row,last row,first column,last column].')
        top=integer(selection[0],'CSV first row',0,h-1)
        bottom=integer(selection[1],'CSV last exclusive row',top+1,h)
        left=integer(selection[2],'CSV first column',0,w-1)
        right=integer(selection[3],'CSV last exclusive column',left+1,w)
    if (bottom-top)*(right-left)>700000:
        raise InputError('CSV exports up to 700,000 grid points. The raw binary layer includes the entire result.')
    stream=StringIO()
    out=csv.writer(stream)
    out.writerow(['row','column',layer.y.name+' ['+layer.y.unit+']',layer.x.name+' ['+layer.x.unit+']',
                  'observed','value ['+layer.units+']'])
    for i in range(top,bottom):
        for j in range(left,right):
            use=layer.valid[i,j]
            out.writerow([i,j,format(layer.y.values[i],'.12g'),format(layer.x.values[j],'.12g'),int(use),
                          format(layer.value[i,j],'.12g') if use else ''])
    return stream.getvalue().encode('utf-8')


def render_members(layers):
    rendered={}
    for one in layers:
        sub=f'layers/{one.id}'
        rendered[f'{sub}/preview.png']=raster_png(one)
        rendered[f'{sub}/support.png']=mask_png(one)
        for name,raw in one.raw().items():
            rendered[f'{sub}/{name}']=raw
        rendered[f'{sub}/info.json']=stable_json(one.spec())
    return rendered


def check_member_name(name):
    pure=PurePosixPath(name)
    if pure.is_absolute() or '..' in pure.parts or len(pure.parts)<1 or str(pure)!=name:
        raise InputError('An evidence item has an invalid archive path.')
    return name


def layer_fingerprints(layers):
    results=[]
    for one in layers:
        hashes={name:sha256(content).hexdigest() for name,content in one.raw().items()}
        results.append({'id':one.id,'fingerprints':hashes,'display_range':list(one.extent)})
    return results


def layer_archive(layer):
    return package({f'{layer.id}/preview.png':raster_png(layer),f'{layer.id}/mask.png':mask_png(layer),
                    f'{layer.id}/info.json':stable_json(layer.spec()),**{f'{layer.id}/{k}':v for k,v in layer.raw().items()}})
