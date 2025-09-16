import librosa
import noisereduce as nr
import soundfile as sf

import librosa.display
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from build_lstm_model import build_lstm_model

def reduce_noise(input_path: str, output_path: str, noise_sample_duration: float = 0.5):
    """
    ตัดเสียงรบกวนจากไฟล์ .m4a และบันทึกเป็น .wav
    
    Parameters:
        input_path (str): path ไปยังไฟล์ .m4a
        output_path (str): path ที่จะบันทึกไฟล์ .wav หลังลด noise แล้ว
        noise_sample_duration (float): ความยาวช่วงเริ่มต้น (วินาที) ที่ใช้เป็น noise profile
    """
    try:
        # โหลดเสียงจาก .m4a
        print("📥 กำลังโหลดเสียง...")
        y, sr = librosa.load(input_path, sr=None)

        # ดึง noise profile จากช่วงต้น
        print("🔧 กำลังลดเสียงรบกวน...")
        noise_sample = y[:int(sr * noise_sample_duration)]

        # ลดเสียงรบกวน
        y_clean = nr.reduce_noise(y=y, y_noise=noise_sample, sr=sr)

        # เซฟเป็น .wav
        sf.write(output_path, y_clean, sr)

        print(f"✅ เสร็จสิ้น: บันทึกไฟล์ลด noise ที่ {output_path}")

    except Exception as e:
        print(f"❌ เกิดข้อผิดพลาด: {e}")

def convert_to_frequency_array(audio_path: str, sr_target: int = 22050, window_duration: float = 5.0, hop_length: int = None, show_plot: bool = False):
    """
    แปลงไฟล์เสียงเป็น spectrogram แบบ dB โดยใช้ STFT window ยาวตามจำนวนวินาทีที่กำหนด

    Parameters:
        audio_path (str): path ไปยังไฟล์เสียง .wav หรือ .m4a
        sr_target (int): sampling rate เป้าหมาย (None = ใช้ sampling rate เดิมของไฟล์)
        window_duration (float): ความยาวของ STFT window (วินาที)
        hop_length (int): จำนวน sample ที่เลื่อนไปในแต่ละ step (None = ใช้ครึ่งหนึ่งของ n_fft)
        show_plot (bool): ถ้า True จะ plot spectrogram

    Returns:
        np.ndarray: 2D Spectrogram (frequency x time) in dB
        int: sampling rate ของเสียง
    """
    try:

        y, sr = librosa.load(audio_path, sr=sr_target)
        n_fft = int(sr * window_duration)
        if hop_length is None:
            # hop_length = n_fft // 2  # ค่าเริ่มต้น: 50% overlap
            hop_length = int(sr * window_duration)

        D = librosa.stft(y, n_fft=n_fft, hop_length=hop_length, window='hann', center=False)
        S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)
    
        # # คำนวณแกนเวลาและความถี่
        # times = librosa.frames_to_time(np.arange(S_db.shape[1]), sr=sr, hop_length=hop_length, n_fft=n_fft)
        # freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

        # # สร้างตาราง time, hz, db
        # rows = []
        # for t_idx, t in enumerate(times):
        #     for f_idx, f in enumerate(freqs):
        #         # rows.append((round(t, 3), round(f, 1), round(S_db[f_idx, t_idx], 2)))
        #         rows.append((round(t + (window_duration / 2), 3), round(f, 1), round(S_db[f_idx, t_idx], 2)))
        #         # rows.append((round(f, 1), round(S_db[f_idx, t_idx], 2)))

        # # Convert to DataFrame และบันทึกเป็น CSV
        # # import pandas as pd
        # df_spectrogram = pd.DataFrame(rows, columns=["time", "hz", "db"])
        # # df_spectrogram = pd.DataFrame(rows, columns=["hz", "db"])
        # df_spectrogram.to_csv("spectrogram_long_format.csv", index=False)
        # print("✅ บันทึกไฟล์: spectrogram_long_format.csv")

        if show_plot:
            plt.figure(figsize=(10, 6))
            
            times = librosa.frames_to_time(
                np.arange(S_db.shape[1]),
                sr=sr,
                hop_length=hop_length,
                n_fft=n_fft
            )
            librosa.display.specshow(S_db, x_coords=times, x_axis='time', y_axis='log', sr=sr)
            
            plt.colorbar(format="%+2.0f dB")
            plt.title(f"Spectrogram (Window={window_duration:.3f}s)")
            plt.tight_layout()
            plt.show()

        # return S_db, sr
        return S_db.T, sr

    except Exception as e:
        print(f"❌ เกิดข้อผิดพลาด: {e}")
        return None, None


# var_threshold = 0.00005
def analyze_accelerometer_file(file_path, light_thresh=1.05, strong_thresh=1.4, awake_thresh=2.5, var_threshold=0.00005):
    """
    วิเคราะห์การขยับจากไฟล์ accelerometer CSV และแยกกรณีวางนิ่งสนิทบนโต๊ะ
    
    Parameters:
        file_path (str): path ไปยังไฟล์ .csv ที่มีคอลัมน์ x, y, z
        light_thresh (float): ขีดจำแนก 'นิ่ง' < เบา
        strong_thresh (float): ขีดจำแนก 'เบา' < แรง
        awake_thresh (float): ขีดจำแนก 'แรง' < ตื่น/ลุก
        var_threshold (float): ถ้า variance ต่ำกว่านี้ → ถือว่าวางบนโต๊ะ

    Returns:
        pd.DataFrame: ตารางข้อมูลพร้อม magnitude และ label
        dict: สรุปจำนวน label
        bool: True ถ้าอุปกรณ์ถูกวางนิ่งสนิทบนโต๊ะ
    """
    df = pd.read_csv(file_path)

    # คำนวณ magnitude
    df["magnitude"] = np.sqrt(df["x"]**2 + df["y"]**2 + df["z"]**2)

    # ตรวจว่าถูกวางนิ่งสนิทหรือไม่
    var = np.var(df["magnitude"])
    print("magnitude: ", df["magnitude"])
    print("var: ", var)
    device_static = var < var_threshold

    # แปะ label 4 ระดับ (ใช้ได้แม้ static)
    conditions = [
        df["magnitude"] < light_thresh,
        (df["magnitude"] >= light_thresh) & (df["magnitude"] < strong_thresh),
        (df["magnitude"] >= strong_thresh) & (df["magnitude"] < awake_thresh),
        df["magnitude"] >= awake_thresh
    ]
    labels = ["นิ่ง", "ขยับเบา", "ขยับแรง", "ตื่น/ลุก"]
    df["label"] = np.select(conditions, labels)

    summary = df["label"].value_counts().to_dict()

    return df, summary, device_static

# # std_threshold = 0.00707  # ≈ sqrt(0.00005)
# def analyze_accelerometer_file(
#     file_path,
#     light_thresh=1.05,
#     strong_thresh=1.4,
#     awake_thresh=2.5,
#     std_threshold=0.00707  # ≈ sqrt(0.00005)
# ):
#     """
#     วิเคราะห์การขยับจากไฟล์ accelerometer CSV และแยกกรณีวางนิ่งสนิทบนโต๊ะโดยใช้ standard deviation
    
#     Parameters:
#         file_path (str): path ไปยังไฟล์ .csv ที่มีคอลัมน์ x, y, z
#         light_thresh (float): ขีดจำแนก 'นิ่ง' < เบา
#         strong_thresh (float): ขีดจำแนก 'เบา' < แรง
#         awake_thresh (float): ขีดจำแนก 'แรง' < ตื่น/ลุก
#         std_threshold (float): ถ้า standard deviation ต่ำกว่านี้ → ถือว่าวางนิ่งสนิท

#     Returns:
#         pd.DataFrame: ตารางข้อมูลพร้อม magnitude และ label
#         dict: สรุปจำนวน label
#         bool: True ถ้าอุปกรณ์ถูกวางนิ่งสนิทบนโต๊ะ
#     """
#     df = pd.read_csv(file_path)

#     # คำนวณ magnitude
#     df["magnitude"] = np.sqrt(df["x"]**2 + df["y"]**2 + df["z"]**2)

#     # ตรวจว่าถูกวางนิ่งสนิทหรือไม่ (ใช้ standard deviation)
#     std = np.std(df["magnitude"])
#     print("Standard Deviation (magnitude):", std)
#     device_static = std < std_threshold

#     # แปะ label 4 ระดับ
#     conditions = [
#         df["magnitude"] < light_thresh,
#         (df["magnitude"] >= light_thresh) & (df["magnitude"] < strong_thresh),
#         (df["magnitude"] >= strong_thresh) & (df["magnitude"] < awake_thresh),
#         df["magnitude"] >= awake_thresh
#     ]
#     labels = ["นิ่ง", "ขยับเบา", "ขยับแรง", "ตื่น/ลุก"]
#     df["label"] = np.select(conditions, labels)

#     summary = df["label"].value_counts().to_dict()

#     return df, summary, device_static





def main():
    print("Hello from the first function!")
    # reduce_noise("audio-test.m4a", "audio_reduced.wav")

    spec_array, sr = convert_to_frequency_array("audio_reduced.wav", window_duration=5.0, show_plot=True)

    # audio_files = ["audio_reduced.wav"] # path to audio files

    # spectrograms = []
    # for i, file in enumerate(audio_files):
    #     # 👇 ขั้นตอนตัดเสียงรบกวน → บันทึก wav ชั่วคราว
    #     cleaned_path = f"cleaned_{i}.wav"
    #     try:
    #         reduce_noise(file, cleaned_path)

    #         # 👇 แปลงเป็น spectrogram
    #         spec = convert_to_frequency_array(cleaned_path, window_duration=5.0)

    #         # ✅ Normalize ต่อไฟล์
    #         spec = (spec - np.mean(spec)) / (np.std(spec) + 1e-6)

    #         spectrograms.append(spec)

    #     except Exception as e:
    #         print(f"❌ Error processing {file}: {e}")

    if spec_array is not None:
        label_results = [0]
        label_map = {0: "Awake", 1: "Light", 2: "Deep", 3: "REM"}

        print("✅ Spectrogram shape (before reshape):", spec_array.shape)  # (time_steps, freq_bins)

        # np.set_printoptions(threshold=np.inf)
        # print("✅ Spectrogram (full):\n", spec_array)
        # np.savetxt("spectrogram.csv", spec_array, delimiter=",", fmt="%.6f")
        # print("✅ บันทึก spectrogram เป็นไฟล์ spectrogram.csv เรียบร้อยแล้ว")

        # print("✅ Spectrogram:", spec_array)
        # print("✅ Spectrogram shape:", spec_array.shape)

        # STEP 2: Normalize (optional but recommended)
        mean = np.mean(spec_array)
        std = np.std(spec_array)
        spec_array = (spec_array - mean) / (std + 1e-6)

        # STEP 3: Reshape for LSTM input
        X = spec_array[np.newaxis, :, :]  # shape: (1, time_steps, freq_bins)
        input_shape = X.shape[1:]         # (time_steps, freq_bins)

        y = np.array(label_results)

        # STEP 4: Build and use model
        model = build_lstm_model(input_shape, num_classes=4)
        model.fit(X, y, epochs=10, batch_size=4)

        # Dummy weights for demonstration (model should be trained first)
        # print("🚧 กำลังใช้ model ที่ยังไม่ได้ train (demo เท่านั้น)")

        # ✅ Predict 1 sample
        sample = X[0][np.newaxis, :, :]
        print("✅ Sample shape:", sample.shape)
        y_pred = model.predict(sample)
        pred_class = np.argmax(y_pred)
        print(f"\n✅ Predict: {pred_class} → {label_map[pred_class]}")
    
    # ส่วนของการวิเคราะห์การขยับจากไฟล์ accelerometer CSV และแยกกรณีวางนิ่งสนิทบนโต๊ะ
    # result_df, summary, is_static = analyze_accelerometer_file("accelerometer.csv")
    # print(result_df)
    # # print(summary)

    # print("สรุป label:", summary)

    # if is_static:
    #     print("📱 มือถือดูเหมือนจะถูกวางอยู่บนโต๊ะนิ่งสนิท")
    # else:
    #     print("🛏️ อุปกรณ์มีการเคลื่อนไหวเล็กน้อย อาจอยู่บนเตียง")


if __name__ == "__main__":
    main()