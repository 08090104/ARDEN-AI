import os,sys,math,subprocess,wave,datetime,shutil,traceback
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageFilter,ImageOps,ImageChops
from imageio_ffmpeg import get_ffmpeg_exe
ROOT=Path(__file__).resolve().parent
FF=get_ffmpeg_exe()
VOICES={'Кыргызча':'kir','Русский':'rus','English':'eng','Записи из voice/':'wav'}
ENGINES={'Орбита • CPU':None,'Wan 2.1 • 1.3B':'Wan-AI/Wan2.1-T2V-1.3B-Diffusers','NVIDIA Cosmos • 7B':'nvidia/Cosmos-1.0-Diffusion-7B-Text2World','LTX Video':'Lightricks/LTX-Video','CogVideoX • 2B':'zai-org/CogVideoX-2b'}
EXAMPLE="""Салам! Менин атым Арден. | A luminous jade satellite unfolds above snow covered mountains, cinematic dawn, slow tracking shot
Мен кыргызча сүйлөйм. | A floating jade sphere sends waves of light over a mountain lake, gentle camera motion
Кел, чогуу кино тарталы! | The jade sphere rises into a sky full of stars, cinematic wide shot"""
FPS=24
def narrate(lines,lang,out,log):
    if lang!='wav':
        import torch
        from transformers import VitsModel,VitsTokenizer
        torch.set_num_threads(min(6,os.cpu_count() or 2))
        model='facebook/mms-tts-'+lang
        cache=ROOT/'models'/lang
        src=str(cache) if (cache/'ready').exists() else model
        log('Загрузка голоса '+model)
        tok=VitsTokenizer.from_pretrained(src)
        net=VitsModel.from_pretrained(src,use_safetensors=True).eval()
        if src==model:
            net.save_pretrained(cache,safe_serialization=True)
            tok.save_pretrained(cache)
            (cache/'ready').touch()
    result=[]
    for i,(line,_) in enumerate(lines,1):
        log(f'Озвучка {i}/{len(lines)}')
        if lang=='wav':
            src=ROOT/'voice'/f'{i:02}.wav'
            if not src.exists():raise ValueError('Нет записи '+str(src))
            a=np.frombuffer(subprocess.check_output([FF,'-v','error','-i',str(src),'-ac','1','-ar','16000','-f','f32le','-']),'<f4')
        else:
            torch.manual_seed(700+i)
            ids=tok(line.lower(),return_tensors='pt')
            if ids.input_ids.shape[-1]<3:raise ValueError('Проверь язык строки '+str(i))
            with torch.inference_mode():a=net(**ids).waveform[0].numpy()
        if not len(a) or np.max(abs(a))<1e-6:raise ValueError('Нет звука в сцене '+str(i))
        a=np.pad(a*.86/np.max(abs(a)),(3200,6400))
        result.append(a)
        with wave.open(str(out/f'{i:02}.wav'),'wb') as f:
            f.setparams((1,2,16000,0,'NONE',''));f.writeframes((a*32767).astype('<i2').tobytes())
    return result

def orbit(size,n,index):
    w,h=size;s=min(size)/720
    cx,cy=w//2,int(h*.46)
    y,x=np.ogrid[:h,:w]
    r=np.hypot(x-cx,y-cy)/(s*205)
    color=np.array([(40,239,201),(88,165,255),(250,164,68)][index%3])
    base=Image.fromarray(np.uint8(np.clip([3,9,19]+np.exp(-r[...,None]**2)*color*.19,0,255)))
    d=ImageDraw.Draw(base)
    rng=np.random.default_rng(98)
    for X,Y,b in rng.random((950,3)):
        d.point((X*w,Y*h),fill=(int(b*75),int(b*120),int(b*146)))
    for i in range(180):
        a=i*math.pi/90
        d.line([(cx+s*l*math.cos(a),cy+s*l*math.sin(a)) for l in (228,239 if i%15==0 else 231)],(45,81,96),max(1,int(s)))
    p=np.arange(1300)
    z=1-2*(p+.5)/len(p);rad=np.sqrt(1-z*z)
    for j in range(n):
        t=j/FPS+index*3.1
        fg=Image.new('RGB',size);d=ImageDraw.Draw(fg)
        amp=yield
        a=p*2.39996+t*.63
        X=rad*np.cos(a);Z=rad*np.sin(a)
        Y=z*.93+Z*.367;Z=Z*.93-z*.367
        scale=s*(133+amp*17+6*np.sin(5*a+8*z+t*3))/(1-Z*.22)
        pts=np.column_stack((cx+X*scale,cy+Y*scale,1+s*(Z+1)*.77))
        cols=np.minimum(255,(.55+.42*Z[:,None])*color+15).astype(int)
        for (u,v,b),c in zip(pts,cols):
            d.ellipse((u-b,v-b,u+b,v+b),tuple(c))
        for k in range(4):
            a=np.linspace(0,2*math.pi,280)+t*(.5+k*.16)
            b=t*.31+k*.89
            u=(174+9*k)*s*np.cos(a);v=(35+33*math.sin(t*.6+k))*s*np.sin(a)
            xy=list(zip(cx+u*math.cos(b)-v*math.sin(b),cy+u*math.sin(b)+v*math.cos(b)))
            for l in range(14):
                d.line(xy[l*20:l*20+21],tuple((color*(l+1)/14).astype(int)),max(1,int(2*s)))
            u,v=xy[-1];d.ellipse((u-4*s,v-4*s,u+4*s,v+4*s),'white')
        for k in range(48):
            u=cx+(k-23.5)*s*4
            b=s*(1.6+(6+amp*38)*math.sin(math.pi*k/47)**2*(.55+.45*math.cos(t*13+k*.7)))
            d.line((u,cy-b,u,cy+b),'white',max(1,int(s*2)))
        glow=fg.resize((w//4,h//4)).filter(ImageFilter.GaussianBlur(2)).resize(size)
        yield ImageChops.add(ImageChops.add(base,glow,scale=.86),fg)

def video_model(engine,log):
    import torch,diffusers
    model=ENGINES[engine]
    cls,frames,H,W,steps={
        'Wan':('WanPipeline',81,480,832,35),'NVIDIA':('CosmosTextToWorldPipeline',121,704,1280,35),
        'LTX':('LTXPipeline',97,480,832,40),'CogVideoX':('CogVideoXPipeline',49,480,720,40)
    }[engine.split()[0]]
    log('Загрузка '+model+' • следи за прогрессом в консоли')
    dtype=torch.float16 if cls.startswith('Cog') else torch.bfloat16
    if dtype==torch.bfloat16 and not torch.cuda.is_bf16_supported():raise ValueError('Для этого режима нужна поддержка BF16. Попробуй CogVideoX.')
    pipe=getattr(diffusers,cls).from_pretrained(model,torch_dtype=dtype,use_safetensors=True)
    pipe.enable_model_cpu_offload()
    if hasattr(pipe.vae,'enable_tiling'):pipe.vae.enable_tiling()
    def render(prompt,i):
        return pipe(prompt=prompt,output_type='pil',height=H,width=W,num_frames=frames,num_inference_steps=steps,
                    generator=torch.Generator(device='cpu').manual_seed(123+i)).frames[0]
    return render

def stamp(sec):
    m=round(sec*1000);return f'{m//3600000:02}:{m//60000%60:02}:{m//1000%60:02},{m%1000:03}'
def create(script,voice,engine,vertical=False,log=print):
    lines=[]
    for row in script.splitlines():
        if not row.strip():continue
        txt,_,prompt=row.partition('|')
        if not txt.strip() or len(txt)>100:raise ValueError('От одной до ста букв в каждой реплике. Раздели длинные фразы.')
        lines.append((txt.strip(),prompt.strip() or txt.strip()))
    if not lines:raise ValueError('Введи сценарий')
    if ENGINES[engine]:
        if engine.startswith('NVIDIA') and Path(sys.prefix).name!='.cosmos':raise ValueError('Запусти COSMOS.cmd по инструкции README.')
        import torch
        if not torch.cuda.is_available():raise ValueError('CUDA недоступна. Выбери Орбиту или установи GPU-режим.')
    out=ROOT/'output'/datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    out.mkdir(parents=True)
    (out/'script.txt').write_text(voice+' / '+engine+'\n'+script,encoding='utf8')
    audio=narrate(lines,VOICES[voice],out,log)
    render=video_model(engine,log) if ENGINES[engine] else None
    size=(720,1280) if vertical else (1280,720)
    w,h=size
    def font(px):return ImageFont.truetype('arial.ttf' if os.name=='nt' else 'DejaVuSans.ttf',px)
    start=0;subs=[];mix=[]
    cmd=[FF,'-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r',str(FPS),'-i','-','-c:v','libx264','-crf','17','-pix_fmt','yuv420p',str(out/'silent.mp4')]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        for i,((txt,prompt),a) in enumerate(zip(lines,audio)):
            n=math.ceil(len(a)*FPS/16000)
            mix.append(np.pad(a,(0,round(n*16000/FPS)-len(a))))
            subs.append(f'{i+1}\n{stamp(start)} --> {stamp(start+n/FPS)}\n{txt}\n\n')
            start+=n/FPS
            log(f'Сцена {i+1} из {len(lines)}')
            if render:frames=render(prompt,i)
            else:g=orbit(size,n,i)
            f=font(32);rows=['']
            for word in txt.split():
                while f.getlength(word)>w-100:
                    k=1
                    while f.getlength(word[:k+1])<=w-100:k+=1
                    rows[-1] and rows.append('')
                    rows[-1]=word[:k];rows.append('');word=word[k:]
                if f.getlength(rows[-1]+' '+word)>w-100:rows.append('')
                rows[-1]=(rows[-1]+' '+word).strip()
            for j in range(n):
                if render:im=ImageOps.fit(frames[min(len(frames)-1,j*len(frames)//n)].convert('RGB'),size)
                else:
                    next(g);part=a[j*16000//FPS:(j+1)*16000//FPS]
                    im=g.send(min(1,float(np.sqrt(np.mean(part**2)))*7))
                d=ImageDraw.Draw(im,'RGBA')
                if not render:
                    d.text((42,35),'A R D E N    /    A U D I O',font=font(16),fill='#b6d4e2')
                    d.text((w-42,35),f'{i+1:02}    /    {len(lines):02}',anchor='ra',font=font(16),fill='#b6d4e2')
                for k,row in enumerate(rows):
                    y=h-77-(len(rows)-1-k)*41
                    d.text((w//2,y),row,font=f,anchor='mm',fill='white',stroke_width=2,stroke_fill='#031122')
                proc.stdin.write(im.tobytes())
    finally:
        proc.stdin.close();rc=proc.wait()
    if rc:raise RuntimeError('FFmpeg '+str(rc))
    (out/'captions.srt').write_text(''.join(subs),encoding='utf8')
    result=out/'ARDEN.mp4'
    subprocess.run([FF,'-v','error','-i',str(out/'silent.mp4'),'-f','s16le','-ar','16000','-ac','1','-i','-','-c:v','copy','-c:a','aac','-movflags','+faststart',str(result)],input=(np.concatenate(mix)*32767).astype('<i2').tobytes(),check=True)
    (out/'silent.mp4').unlink()
    return result

def gui():
    import tkinter as tk
    from tkinter import ttk,messagebox
    from threading import Thread
    win=tk.Tk();win.title('ARDEN  /  Video Studio    0.1');win.geometry('900x660');win.minsize(790,610)
    bg='#0b111b';fg='#eaf2fc';mint='#72ebcc'
    win.configure(bg=bg)
    def label(txt,sz=11,color=fg):
        l=tk.Label(win,text=txt,font=('Segoe UI',sz),bg=bg,fg=color,anchor='w')
        l.pack(fill='x',padx=28,pady=5);return l
    label('A R D E N    /    VIDEO STUDIO',19,mint)
    label('01     Сценарий     •     одна строка на сцену',14)
    label('Реплика | Описание кадра по-английски. В «Орбите» на картинку влияет только голос.',10)
    box=tk.Text(win,bg='#152334',fg=fg,insertbackground=mint,wrap='word',font=('Segoe UI',12),height=9,padx=14,pady=10,relief='flat',spacing3=8)
    box.pack(fill='both',expand=True,padx=28,pady=6);box.insert('1.0',EXAMPLE)
    label('02     Голос, движок и формат',14)
    bar=tk.Frame(win,bg=bg);bar.pack(fill='x',padx=28,pady=7)
    def menu(opts,width):
        m=ttk.Combobox(bar,values=list(opts),state='readonly',font=('Segoe UI',11),width=width)
        m.current(0);m.pack(side='left',padx=(0,12));return m
    lang=menu(VOICES,18);engine=menu(ENGINES,26);ratio=menu(['16:9   HD','9:16   Reels'],14)
    label('Голоса Meta MMS только для некоммерческого использования. Можно подключить свои WAV.',10,'#ffc480')
    label('Первая загрузка требует интернета. Видеомодели могут занять десятки ГБ.',10)
    status=label('Готово к запуску',11,mint)
    def log(msg):
        print(msg,flush=True);win.after(0,lambda:status.config(text=msg[:95]))
    def run():
        args=(box.get('1.0','end'),lang.get(),engine.get(),ratio.current()==1)
        if ENGINES[args[2]] and not messagebox.askokcancel('Загрузка модели',f'{ENGINES[args[2]]}\nПроверь условия в README и свободное место. Загрузить или использовать локальную копию?'):return
        btn.config(state='disabled')
        def job():
            try:
                path=create(*args,log=log);log('Готово • '+str(path.parent.name))
                os.startfile(str(path.parent))
            except Exception as e:
                traceback.print_exc();log('Ошибка • '+str(e))
                win.after(0,lambda msg=str(e):messagebox.showerror('ARDEN',msg[:1000]))
            finally:win.after(0,lambda:btn.config(state='normal'))
        Thread(target=job,daemon=True).start()
    btn=tk.Button(win,text='Создать видео   →',command=run,bg=mint,fg=bg,font=('Segoe UI',13,'bold'),relief='flat',pady=10)
    btn.pack(fill='x',padx=28,pady=(8,22))
    win.mainloop()
if __name__=='__main__':gui()
