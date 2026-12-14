from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import signal

base = Path(__file__).resolve().parent
out = base / 'wyniki'
out.mkdir(exist_ok=True)
np.set_printoptions(precision=4, suppress=True, linewidth=180)

# Lab 1: the assigned spectrum contains eleven values. A second example
# pads this spectrum to 16 bins; it is a different transform length.
X = np.array([6, 4, 4, 5, 3, 4, 5, 0, 0, 0, 0], dtype=complex)
sa = {}
fig, axs = plt.subplots(2, 1, figsize=(9, 6), constrained_layout=True)
with (out/'SA_matrices.txt').open('w', encoding='utf-8') as f:
    for ax, N in zip(axs, (11, 16)):
        Xn = np.pad(X, (0, N-len(X)))
        k = np.arange(N)
        K = np.outer(k, k)
        W = np.exp(2j*np.pi*K/N)
        x = W @ Xn / N
        err = np.max(np.abs(x - np.fft.ifft(Xn)))
        recover = np.max(np.abs(W.conj() @ x - Xn))
        print(f'N={N}\nK=\n{K}\nW=\n{W}\nx=\n{x}\n', file=f)
        ax.stem(k, x.real, linefmt='C0-', markerfmt='C0o', basefmt='k-', label='Real')
        ax.stem(k+.12, x.imag, linefmt='C1-', markerfmt='C1s', basefmt=' ', label='Imaginary')
        ax.set(title=f'IDFT of assigned spectrum, N={N}', xlabel='Sample k', ylabel='Amplitude')
        ax.grid(alpha=.25); ax.legend()
        sa[str(N)]={'ifft_error':float(err),'dft_error':float(recover),'samples':[[float(v.real),float(v.imag)] for v in x], 'max_imag':float(np.max(np.abs(x.imag)))}
fig.savefig(out/'SA_synthesis.png',dpi=180); plt.close(fig)

# Sampling and reconstruction: the 15 Hz tone aliases to 5 Hz at fs=20 Hz.
fs = 20.; ts=np.arange(0,1,1/fs); fine=np.linspace(0, .95, 1901)
original=lambda t: np.sin(2*np.pi*5*t)+np.cos(2*np.pi*15*t)
samples=original(ts)
recon=np.sinc(fs*(fine[:,None]-ts[None,:])) @ samples
alias_model=lambda t: np.sin(2*np.pi*5*t)+np.cos(2*np.pi*5*t)
alias=alias_model(fine)
levels=np.linspace(.1,2.,4); vals=np.array([.1,.5,1.,1.5,2.]); q=levels[np.argmin(np.abs(vals[:,None]-levels),axis=1)]; qe=q-vals
fig,axs=plt.subplots(2,1,figsize=(9,6),constrained_layout=True)
axs[0].plot(fine,original(fine),label='Original 5 Hz + 15 Hz',alpha=.65); axs[0].plot(fine,recon,label='Finite sinc reconstruction',linewidth=1.5); axs[0].stem(ts,samples,linefmt='k:',markerfmt='ko',basefmt=' ',label='20 Hz samples'); axs[0].set(xlabel='Time (s)',ylabel='Amplitude',title='Sampling and reconstruction'); axs[0].legend(); axs[0].grid(alpha=.25)
axs[1].plot(fine,alias,label='5 Hz alias model'); axs[1].plot(fine,recon,label='Finite sinc interpolation',alpha=.7); axs[1].set(xlabel='Time (s)',ylabel='Amplitude',title='Alias and finite-record boundary effects'); axs[1].legend(); axs[1].grid(alpha=.25)
fig.savefig(out/'sampling.png',dpi=180);plt.close(fig)
sampling={'fs_hz':fs,'input_hz':[5,15],'alias_hz':5,'sample_model_max_error':float(np.max(np.abs(samples-alias_model(ts)))),'quantizer_levels':levels.tolist(),'input':vals.tolist(),'quantized':q.tolist(),'error_q_minus_x':qe.tolist(),'mse':float(np.mean(qe**2))}

# Lab 5: random-walk realisation and Welch PSD; empirical ACF on levels
# is descriptive, not a proof of stationarity.
rng=np.random.default_rng(42); increments=rng.normal(size=4096); walk=np.cumsum(increments); centered=walk-walk.mean()
acf=signal.correlate(centered,centered,mode='full',method='fft')[len(walk)-1:]; acf=acf/acf[0]
freq,psd=signal.welch(walk,fs=1.0,nperseg=512,detrend='constant'); fd,pd=signal.welch(increments,fs=1.0,nperseg=512,detrend='constant')
fig,axs=plt.subplots(3,1,figsize=(9,8),constrained_layout=True)
axs[0].plot(walk,lw=.8);axs[0].set(title='Random walk: cumulative Gaussian noise',xlabel='Sample',ylabel='Amplitude');axs[0].grid(alpha=.2)
axs[1].plot(np.arange(201),acf[:201]);axs[1].set(title='Sample ACF of levels (one non-stationary realisation)',xlabel='Lag',ylabel='ACF');axs[1].grid(alpha=.2)
axs[2].semilogy(freq[1:],psd[1:],label='Walk');axs[2].semilogy(fd[1:],pd[1:],label='Increments');axs[2].set(title='Welch PSD estimate',xlabel='Frequency (cycles/sample)',ylabel='Power / frequency');axs[2].legend();axs[2].grid(alpha=.2)
fig.savefig(out/'random_walk.png',dpi=180);plt.close(fig)
rp={'n':len(walk),'seed':42,'increment_mean':float(increments.mean()),'increment_variance':float(increments.var()),'first_half_variance':float(np.var(walk[:2048])),'second_half_variance':float(np.var(walk[2048:])),'acf_lag1':float(acf[1]),'psd_low':float(psd[1]),'psd_high':float(psd[-1])}

(out/'first_metrics.json').write_text(json.dumps({'SA':sa,'sampling':sampling,'RP':rp},indent=2),encoding='utf-8')
print(json.dumps({'sampling':sampling,'RP':rp,'SA_errors':{k:{'ifft_error':v['ifft_error'],'dft_error':v['dft_error'],'max_imag':v['max_imag']} for k,v in sa.items()}},indent=2))
