import numpy as np
import scipy.io.wavfile as wavfile
import matplotlib.pyplot as plt

# СИНТЕЗ ИСХОДНОГО СИГНАЛА
fd = 44100  # Частота дискретизации
T = 1.0  # Длительность
N = 44100 # Отсчеты
t = np.linspace(0, T, N, endpoint=False)

# Создаем простой сигнал (сумма гармоник 440 Гц и 880 Гц)
s = 0.5 * np.cos(2 * np.pi * 440 * t) + 0.3 * np.sin(2 * np.pi * 880 * t)
wavfile.write("original.wav", fd, np.int16(s * 32767))


# ПРЯМОЕ ПРЕОБРАЗОВАНИЕ ФУРЬЕ
c = np.fft.rfft(s)


# ВНЕДРЕНИЕ И ОБРАТНОЕ ДПФ
A_sec = 0.001  # Амплитуда секретного сигнала
m = 1500  # Номер гармоники

c_stego = c.copy()
c_stego[m] += A_sec * (N / 2)

# Обратное преобразование
s_stego = np.fft.irfft(c_stego, n=N)
wavfile.write("stego.wav", fd, np.int16(s_stego * 32767))


# ЧИСЛЕННЫЙ ЭКСПЕРИМЕНТ
# Энергия исходного сигнала
energy_signal = np.sum(np.abs(c) ** 2)

# Массивы для графика
harmonics = np.arange(100, 5000, 100)
psnr_values = []

for m_test in harmonics:
    c_test = c.copy()

    c_test[m_test] += A_sec * (N / 2)

    # Энергия разности
    energy_diff = np.sum(np.abs(c_test - c) ** 2)

    psnr = 10 * np.log10(energy_signal / energy_diff)
    psnr_values.append(psnr)

# График
plt.figure(figsize=(10, 5))
plt.plot(harmonics, psnr_values, marker='o', color='b', linestyle='-')
plt.title('Зависимость PSNR от номера возмущаемой гармоники $m$')
plt.xlabel('Номер гармоники $m$')
plt.ylabel('PSNR, дБ')
plt.grid(True)
plt.savefig("psnr_plot.png")
plt.show()