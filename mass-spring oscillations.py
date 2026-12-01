import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
from scipy.fft import rfft, rfftfreq
from scipy.signal import butter, filtfilt, find_peaks
from generate_data import simulate_sensor

"""Exact symbolic solution"""
t = sp.symbols("t", positive=True, real=True)
x = sp.Function("x")(t)

m = 2 # mass (kg)
k = 200  # spring stiffness (N/m)

ode = sp.Eq(m * x.diff(t, 2) + k * x, 0)

sol = sp.dsolve(ode, x, ics={x.subs(t, 0): 1.5, x.diff(t).subs(t, 0): 0})
print("x(t) =", sol.rhs)

x_exact_fn = sp.lambdify(t, sol.rhs, modules="numpy")

"""Frequency-domain diagnosis"""
t_num, raw_signal, clean_signal, fs = simulate_sensor(x_exact_fn)
N = len(raw_signal)

freqs = rfftfreq(N, d=1 / fs)
amplitude = 2 / N * np.abs(rfft(raw_signal))

peaks, _ = find_peaks(amplitude)
top2 = peaks[np.argsort(amplitude[peaks])[-2:]]
dominant = np.sort(freqs[top2])
print(f"Dominant frequencies: {dominant[0]:.2f} Hz and {dominant[1]:.2f} Hz")

f0 = np.sqrt(k / m) / (2 * np.pi)
print(f"Natural frequency f0 = {f0:.3f} Hz")
print(f"Frequency resolution = {freqs[1]:.2f} Hz")

"""Low-pass filtering and error reduction"""
# Cutoff at 10 Hz to preserve the oscillator signal while removing the 60 Hz interference.
cutoff = 10.0
b, a = butter(4, cutoff, btype="low", fs=fs)
recovered_signal = filtfilt(b, a, raw_signal)

def rmse(y, y_clean):
    #Return the root mean square error between y and y_clean.
    return np.sqrt(np.mean((y - y_clean) ** 2))

print(f"RMSE before filtering: {rmse(raw_signal, clean_signal):.4f} m")
print(f"RMSE after filtering: {rmse(recovered_signal, clean_signal):.4f} m")

"""Visualization"""
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Left: raw time series
axes[0].plot(t_num, raw_signal)
axes[0].set_title("Raw signal")
axes[0].set_xlabel("Time (s)")
axes[0].set_ylabel("Displacement (m)")

# Middle: amplitude spectrum from 0 to 100 Hz with the filter cutoff marked
mask = freqs <= 100
axes[1].plot(freqs[mask], amplitude[mask])
axes[1].axvline(cutoff, color="r", linestyle="--", label="Cutoff 10 Hz")
axes[1].set_title("Amplitude spectrum")
axes[1].set_xlabel("Frequency (Hz)")
axes[1].set_ylabel("Amplitude (m)")
axes[1].legend()

# Right: time-domain comparison over the first 2 seconds
w = t_num <= 2
axes[2].plot(t_num[w], raw_signal[w], alpha=0.4, label="raw_signal")
axes[2].plot(t_num[w], recovered_signal[w], label="recovered_signal")
axes[2].plot(t_num[w], clean_signal[w], "k--", label="clean_signal")
axes[2].set_title("Time-domain comparison")
axes[2].set_xlabel("Time (s)")
axes[2].set_ylabel("Displacement (m)")
axes[2].legend()

plt.tight_layout()
plt.show()