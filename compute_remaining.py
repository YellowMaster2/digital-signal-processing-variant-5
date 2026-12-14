from pathlib import Path
import json, time, warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import signal, ndimage
from statsmodels.tsa.arima.model import ARIMA

base=Path(__file__).resolve().parent; out=base/'wyniki'; out.mkdir(exist_ok=True)
metrics={}

# Windowing: variant 5; frequencies are interpreted modulo fs and alias.
fs=400.; N=2000; n=np.arange(N); freq=[300.,300.25,299.75]; amplitudes=[2.,.2,.02]
x=sum(a*np.sin(2*np.pi*f*n/fs) for a,f in zip(amplitudes,freq))
windows={'Rectangular':np.ones(N),'Hann':signal.windows.hann(N,sym=False),'Hamming':signal.windows.hamming(N,sym=False),'Blackman':signal.windows.blackman(N,sym=False)}
L=131072; f=np.fft.rfftfreq(L,1/fs); fig,axs=plt.subplots(2,1,figsize=(9,7),constrained_layout=True)
for name,w in windows.items():
    X=np.abs(np.fft.rfft(x*w,n=L)); X/=X.max(); axs[0].plot(f,20*np.log10(np.maximum(X,1e-8)),label=name)
    W=np.abs(np.fft.rfft(w,n=L)); W/=W.max(); axs[1].plot(f,20*np.log10(np.maximum(W,1e-8)),label=name)
axs[0].set(xlim=(98,102),ylim=(-100,3),xlabel='Frequency (Hz)',ylabel='Normalized magnitude (dB)',title='Windowed three-tone spectrum; sampled aliases near 100 Hz')
axs[1].set(xlim=(0,2),ylim=(-100,3),xlabel='Offset from zero (Hz)',ylabel='Normalized magnitude (dB)',title='Normalized DTFT magnitude of the windows')
for ax in axs: ax.legend();ax.grid(alpha=.25)
fig.savefig(out/'windowing.png',dpi=180);plt.close(fig)
metrics['windowing']={'fs':fs,'N':N,'duration_s':N/fs,'bin_spacing_hz':fs/N,'nominal_hz':freq,'amplitudes':amplitudes,'alias_hz':[100.,99.75,100.25], 'max_sample_amplitude':float(np.max(np.abs(x)))}

# FIR, IIR and adaptive noise cancellation on the same reproducible signal.
rng=np.random.default_rng(42); fs2=200.; t=np.arange(2000)/fs2; clean=np.sin(2*np.pi*5*t); noise=rng.normal(0,.5,len(t)); primary=clean+noise
fir=signal.lfilter([.5,.3,.1],[1.],primary);iir=signal.lfilter([.3,.4,.3],[1.,-.4,.2],primary)
M=4;mu=.05; w=np.zeros(M); hist=np.zeros(M); adaptive=np.zeros(len(t))
for i in range(len(t)):
    hist[1:]=hist[:-1].copy();hist[0]=noise[i]; error=primary[i]-w@hist;w+=mu*error*hist;adaptive[i]=error
sl=slice(200,None)
mse=lambda a:float(np.mean((a[sl]-clean[sl])**2))
fig,ax=plt.subplots(2,1,figsize=(9,6),constrained_layout=True)
ax[0].plot(t[:200],clean[:200],label='Clean',lw=1.5);ax[0].plot(t[:200],primary[:200],label='Noisy',alpha=.5);ax[0].legend();ax[0].set(title='Clean and noisy input',xlabel='Time (s)',ylabel='Amplitude')
ax[1].plot(t[:200],clean[:200],label='Clean',lw=1.5);ax[1].plot(t[:200],fir[:200],label='FIR');ax[1].plot(t[:200],iir[:200],label='IIR',alpha=.75);ax[1].plot(t[:200],adaptive[:200],label='LMS error',alpha=.8);ax[1].legend();ax[1].set(title='Filter outputs',xlabel='Time (s)',ylabel='Amplitude')
for a in ax:a.grid(alpha=.25)
fig.savefig(out/'filtering.png',dpi=180);plt.close(fig)
metrics['filtering']={'mu':mu,'M':M,'noise_sd':.5,'fir_b':[.5,.3,.1],'iir_b':[.3,.4,.3],'iir_a':[1,-.4,.2],'noisy_mse':mse(primary),'fir_mse':mse(fir),'iir_mse':mse(iir),'lms_mse':mse(adaptive),'final_lms_weights':w.tolist(),'exclude_first_samples':200}

# Random walk: chronological train/test forecasts in original units.
rng=np.random.default_rng(42); series=np.cumsum(rng.normal(size=500));train=series[:400];test=series[400:]
fig,ax=plt.subplots(figsize=(9,4),constrained_layout=True);ax.plot(np.arange(350,400),train[350:],label='Train');ax.plot(np.arange(400,500),test,label='Test',color='black')
models={}
with warnings.catch_warnings(record=True) as caught:
 warnings.simplefilter('always')
 for name,order in [('AR(1)',(1,0,0)),('ARIMA(1,1,0)',(1,1,0)),('ARIMA(2,1,2)',(2,1,2))]:
    fit=ARIMA(train,order=order).fit(); pred=np.asarray(fit.forecast(len(test))); err=pred-test
    models[name]={'rmse':float(np.sqrt(np.mean(err**2))),'mae':float(np.mean(np.abs(err))),'aic':float(fit.aic),'converged':bool(fit.mle_retvals.get('converged',False))}
    ax.plot(np.arange(400,500),pred,label=name)
models['warning_messages']=[str(x.message) for x in caught]
ax.set(title='Random-walk forecasts (100-step horizon)',xlabel='Sample',ylabel='Level');ax.grid(alpha=.25);ax.legend();fig.savefig(out/'arima.png',dpi=180);plt.close(fig)
metrics['AR_MA']={'seed':42,'train':400,'test':100,'models':models}

# Synthetic image and audio: rings and two tones, spatial/audio filtering.
side=256; yy,xx=np.indices((side,side));radius=np.sqrt((xx-127.5)**2+(yy-127.5)**2);img=np.zeros((side,side))
for radius0 in [25,50,75,100]: img[np.abs(radius-radius0)<2]=1
F=np.fft.fftshift(np.fft.fft2(img)); spectrum=np.log1p(np.abs(F)); fy,fx=np.indices(img.shape);mask=((fy-128)**2+(fx-128)**2)<=30**2
low=np.fft.ifft2(np.fft.ifftshift(F*mask)).real;high=np.fft.ifft2(np.fft.ifftshift(F*(~mask))).real
afs=8000;seconds=3; ta=np.arange(afs*seconds)/afs; audio=.5*np.sin(2*np.pi*440*ta)+.5*np.sin(2*np.pi*880*ta)
sos=signal.butter(6,650,btype='lowpass',fs=afs,output='sos');audio_f=signal.sosfiltfilt(sos,audio);ff,pp=signal.periodogram(audio,fs=afs);_,ppf=signal.periodogram(audio_f,fs=afs)
def at(a,f0):return float(a[np.argmin(np.abs(ff-f0))])
fig,ax=plt.subplots(2,2,figsize=(9,7),constrained_layout=True);ax[0,0].imshow(img,cmap='gray');ax[0,0].set_title('Synthetic concentric rings');ax[0,1].imshow(spectrum,cmap='magma');ax[0,1].set_title('log(1 + |2D FFT|)');ax[1,0].imshow(low,cmap='gray');ax[1,0].set_title('Frequency-domain low-pass reconstruction');ax[1,1].imshow(high,cmap='gray');ax[1,1].set_title('Frequency-domain high-pass reconstruction')
for a in ax.flat:a.axis('off')
fig.savefig(out/'image_audio.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(3,1,figsize=(9,7),constrained_layout=True);ax[0].plot(ta[:240],audio[:240]);ax[0].set(title='Audio waveform',xlabel='Time (s)',ylabel='Amplitude')
ax[1].semilogy(ff,pp+1e-15,label='Original');ax[1].semilogy(ff,ppf+1e-15,label='Low-pass filtered');ax[1].set(xlim=(0,1500),xlabel='Frequency (Hz)',ylabel='Power spectral density');ax[1].legend()
sf,st,S=signal.spectrogram(audio,fs=afs,nperseg=512,noverlap=384);ax[2].pcolormesh(st,sf,10*np.log10(S+1e-14),shading='auto',cmap='magma',vmin=-90,vmax=-10);ax[2].set(ylim=(0,1500),xlabel='Time (s)',ylabel='Frequency (Hz)',title='Spectrogram (dB)')
fig.savefig(out/'audio_analysis.png',dpi=180);plt.close(fig)
metrics['image_audio']={'image_shape':[side,side],'rings_pixels':[25,50,75,100],'frequency_mask_radius_bins':30,'reconstruction_max_error':float(np.max(np.abs(low+high-img))),'audio_fs':afs,'duration':seconds,'tones_hz':[440,880],'lowpass_hz':650,'power_440_before':at(pp,440),'power_440_after':at(ppf,440),'power_880_before':at(pp,880),'power_880_after':at(ppf,880)}

# ECG: reproducible synthetic P-QRS-T waveform, explicitly not patient data.
fs3=400; simt=np.arange(15*fs3)/fs3; rng=np.random.default_rng(42)
ecg400=.15*np.sin(2*np.pi*.25*simt)+rng.normal(0,.045,len(simt))
for center in np.arange(.6,15.,.8):
 for offset,width,amp in [(-.18,.035,.15),(-.035,.010,-.18),(0,.012,1.3),(.04,.014,-.28),(.24,.065,.30)]:
  ecg400 += amp*np.exp(-.5*((simt-center-offset)/width)**2)
ecg8=ecg400[:8*fs3];ecgt=np.arange(len(ecg8))/fs3
sos=signal.butter(4,[.8,38],btype='bandpass',fs=fs3,output='sos');ecgf=signal.sosfiltfilt(sos,ecg8)
peaks,_=signal.find_peaks(ecgf,distance=int(.35*fs3),prominence=.35); rr=np.diff(peaks)/fs3; hr=60/rr
fig,ax=plt.subplots(2,1,figsize=(9,6),constrained_layout=True);ax[0].plot(ecgt,ecg8,label='Input',alpha=.65);ax[0].plot(ecgt,ecgf,label='Filtered');ax[0].plot(ecgt[peaks],ecgf[peaks],'rx',label='Detected peaks');ax[0].set(title='Synthetic ECG, 0.8–38 Hz bandpass',xlabel='Time (s)',ylabel='Amplitude (a.u.)');ax[0].legend();ax[0].grid(alpha=.25)
ax[1].plot(ecgt[peaks[1:]],hr,'o-');ax[1].set(title='Instantaneous heart rate from successive detections',xlabel='Time (s)',ylabel='Beats/min');ax[1].grid(alpha=.25)
fig.savefig(out/'ECG.png',dpi=180);plt.close(fig)
metrics['ECG']={'source':'synthetic Gaussian P-QRS-T waveforms with noise and baseline drift, seed 42','seconds':8,'fs':400,'band_hz':[.8,38],'r_peaks':peaks.tolist(),'beats_detected':len(peaks),'heart_rate_mean_bpm':float(hr.mean()) if len(hr) else None,'heart_rate_min_bpm':float(hr.min()) if len(hr) else None,'heart_rate_max_bpm':float(hr.max()) if len(hr) else None}

# Block-streamed causal filter; continuous-time Kalman-Bucy approximation.
raw=ecg400[:15*fs3];block=200;zi=np.zeros((sos.shape[0],2));chunks=[];times=[]
for i in range(0,len(raw),block):
 start=time.perf_counter();v,zi=signal.sosfilt(sos,raw[i:i+block],zi=zi);times.append(time.perf_counter()-start);chunks.append(v)
stream=np.concatenate(chunks);onepass=signal.sosfilt(sos,raw); maxerr=float(np.max(np.abs(stream-onepass)))
rng=np.random.default_rng(42);dt=.001;count=10000;a=-.8;Q=1.5;R=.7;truth=np.zeros(count);estimate=np.zeros(count);P=np.empty(count);P[0]=1.
for i in range(1,count):
 dw=rng.normal(scale=np.sqrt(dt));dv=rng.normal(scale=np.sqrt(dt));truth[i]=truth[i-1]+a*truth[i-1]*dt+np.sqrt(Q)*dw
 dy=truth[i-1]*dt+np.sqrt(R)*dv; gain=P[i-1]/R
 estimate[i]=estimate[i-1]+a*estimate[i-1]*dt+gain*(dy-estimate[i-1]*dt)
 P[i]=P[i-1]+(2*a*P[i-1]+Q-P[i-1]**2/R)*dt
fig,ax=plt.subplots(2,1,figsize=(9,6),constrained_layout=True);tt=np.arange(len(raw))/fs3;ax[0].plot(tt,raw,alpha=.45,label='Synthetic ECG input');ax[0].plot(tt,stream,label='Causal streamed output');ax[0].set(title='Block processing, 200 samples/block',xlabel='Time (s)',ylabel='Amplitude (a.u.)');ax[0].legend()
tt=np.arange(count)*dt;ax[1].plot(tt,truth,label='Simulated state');ax[1].plot(tt,estimate,label='Kalman-Bucy estimate');ax[1].set(title='Continuous stochastic model, Euler approximation',xlabel='Time (s)',ylabel='State');ax[1].legend()
for a_ in ax:a_.grid(alpha=.25)
fig.savefig(out/'realtime.png',dpi=180);plt.close(fig)
metrics['realtime']={'fs':400,'seconds':15,'block_samples':200,'blocks':len(chunks),'block_duration_s':.5,'median_compute_ms':1000*float(np.median(times)),'max_compute_ms':1000*float(np.max(times)),'max_block_vs_full_difference':maxerr,'a':a,'Q':Q,'R':R,'dt':dt,'kalman_rmse':float(np.sqrt(np.mean((truth-estimate)**2))),'zero_baseline_rmse':float(np.sqrt(np.mean(truth**2))),'P_final':float(P[-1])}
(out/'remaining_metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8');print(json.dumps(metrics,indent=2))
