import os
import sys
import json
import time
import shutil
import gc

# 显式导入 numpy 子模块（解决 PyInstaller 打包后 ModuleNotFoundError）
import numpy as np
import numpy.core._methods
import numpy.core.function_base

from tkinter import Tk, filedialog, messagebox
import moviepy
from moviepy.editor import VideoFileClip
from faster_whisper import WhisperModel


# ==============================================
# 工具核心参数（低配适配）
# ==============================================

# --- 语音识别参数 ---
# i3-4160 建议用 tiny（~75MB，速度快4倍），对粗剪够用了
# 如果你能接受慢一点但更准，改成 "base"（~150MB）
WHISPER_MODEL = "tiny"
COMPUTE_TYPE = "int8"       # CPU 推理用 int8 量化，内存占用最小
CPU_THREADS = 2             # i3-4160 只有2个物理核，设多了反而慢

# --- 高光检测参数 ---
HIGHLIGHT_THRESHOLD = 1.3   # 音量超过平均值1.3倍算高光
HIGHLIGHT_PADDING = 2.0     # 高光前后各补2秒
HIGHLIGHT_MIN_LEN = 3.0     # 最短3秒才算高光

# --- 视频参数 ---
VIDEO_WIDTH = 1920
VIDEO_HEIGHT = 1080
VIDEO_FPS = 30

# --- 内存保护 ---
MAX_AUDIO_MINUTES = 60      # 超过60分钟的视频，音频降采样处理

# ffmpeg 路径（打包时把 ffmpeg.exe 放在同目录下即可）
FFMPEG_PATH = ""


def _get_ffmpeg_path():
    """获取 ffmpeg 路径，优先使用同目录下的 ffmpeg.exe"""
    if FFMPEG_PATH and os.path.isfile(FFMPEG_PATH):
        return FFMPEG_PATH

    local_ffmpeg = os.path.join(os.path.dirname(sys.executable), "ffmpeg.exe")
    if os.path.isfile(local_ffmpeg):
        return local_ffmpeg

    script_ffmpeg = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ffmpeg.exe")
    if os.path.isfile(script_ffmpeg):
        return script_ffmpeg

    return None


def _setup_ffmpeg():
    """配置 ffmpeg 路径，让 moviepy 能找到"""
    ffmpeg = _get_ffmpeg_path()
    if ffmpeg:
        os.environ["FFMPEG_BINARY"] = ffmpeg
        os.environ["IMAGEMAGICK_BINARY"] = ""
        return True
    return False


def select_video():
    """选择视频文件"""
    root = Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    file_path = filedialog.askopenfilename(
        title="选择要处理的电影/电视剧",
        filetypes=[("视频文件", "*.mp4 *.mkv *.mov *.avi *.flv")]
    )
    root.destroy()
    return file_path


def extract_subtitles(video_path, output_dir):
    """提取台词和字幕（低配优化版）"""
    print("\n【1/4】正在提取视频台词...")
    print(f"当前模型：{WHISPER_MODEL} | 线程数：{CPU_THREADS} | 量化：{COMPUTE_TYPE}")

    model_size_mb = {"tiny": 75, "base": 150, "small": 500}
    est_size = model_size_mb.get(WHISPER_MODEL, 150)
    print(f"提示：首次运行会下载AI模型（约{est_size}MB），请耐心等待")

    # 预估耗时（i3-4160 上的粗略参考）
    est_speed = {
        "tiny": "约3-5分钟/小时视频",
        "base": "约10-15分钟/小时视频",
        "small": "约30分钟+/小时视频"
    }
    print(f"预估速度：{est_speed.get(WHISPER_MODEL, '较慢')}")

    # 模型保存路径
    model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "whisper_models")
    os.makedirs(model_dir, exist_ok=True)

    print("正在加载模型...", end="", flush=True)
    try:
        model = WhisperModel(
            WHISPER_MODEL,
            device="cpu",
            compute_type=COMPUTE_TYPE,
            num_workers=CPU_THREADS,
            download_root=model_dir
        )
        print(" 完成！")
    except Exception as e:
        print(f" 失败！")
        print(f"❌ 模型加载失败：{e}")
        print("解决方案：")
        print(" 1. 检查网络连接（首次需要下载模型）")
        print(" 2. 如果网络不好，手动下载模型放到 whisper_models 文件夹")
        print(" 3. 如果内存不足，把 WHISPER_MODEL 改成 'tiny'")
        raise

    print("正在识别语音，请耐心等待（低配CPU会比较慢）...", flush=True)
    start_time = time.time()

    try:
        segments, info = model.transcribe(
            video_path,
            language="zh",
            beam_size=0,       # 0 = 最快模式（贪心解码），牺牲一点精度换速度
            word_timestamps=False,
            vad_filter=True,   # 开启 VAD 过滤静音段，减少无效计算
            vad_parameters=dict(
                min_silence_duration_ms=500,  # 500ms以上静音才切分
                speech_pad_ms=200,            # 语音前后补200ms
            ),
        )

        # 逐段处理并实时显示进度
        all_segments = []
        last_print = time.time()

        for seg in segments:
            all_segments.append(seg)
            # 每5秒打印一次进度
            if time.time() - last_print > 5:
                elapsed = seg.end
                total_est = info.duration
                if total_est > 0:
                    pct = min(elapsed / total_est * 100, 99)
                    print(f"  进度：{pct:.0f}%（已处理 {elapsed:.0f}秒 / 共 {total_est:.0f}秒）", flush=True)
                last_print = time.time()

    except Exception as e:
        print(f"\n❌ 语音识别失败：{e}")
        print("如果报内存不足，尝试：")
        print(" 1. 把 WHISPER_MODEL 改成 'tiny'")
        print(" 2. 处理较短的视频（30分钟以内）")
        raise

    segments = all_segments
    cost_time = time.time() - start_time
    print(f"语音识别耗时：{cost_time:.1f}秒")

    if not segments:
        print("⚠️ 未识别到任何台词，可能是视频没有语音或语言设置不对")
        return None

    # 生成纯文字台词稿
    text_file = os.path.join(output_dir, "台词稿.txt")
    full_text = "".join([seg.text.strip() for seg in segments])
    with open(text_file, "w", encoding="utf-8") as f:
        f.write(full_text)

    # 生成SRT字幕
    srt_file = os.path.join(output_dir, "字幕.srt")
    with open(srt_file, "w", "utf-8") as f:
        for i, seg in enumerate(segments, 1):
            start_h = int(seg.start // 3600)
            start_m = int((seg.start % 3600) // 60)
            start_s = int(seg.start % 60)
            start_ms = int((seg.start % 1) * 1000)
            end_h = int(seg.end // 3600)
            end_m = int((seg.end % 3600) // 60)
            end_s = int(seg.end % 60)
            end_ms = int((seg.end % 1) * 1000)

            f.write(f"{i}\n")
            f.write(f"{start_h:02d}:{start_m:02d}:{start_s:02d},{start_ms:03d} --> "
                   f"{end_h:02d}:{end_m:02d}:{end_s:02d},{end_ms:03d}\n")
            f.write(f"{seg.text.strip()}\n\n")

    print(f"✅ 台词提取完成！共 {len(segments)} 句，耗时 {cost_time:.1f}秒")
    print(f"  台词稿：{text_file}")
    print(f"  字幕：{srt_file}")
    return srt_file


def detect_highlights(video_path, output_dir, clip=None):
    """检测高光片段（低配内存优化版）"""
    print("\n【2/4】正在检测高光片段...")

    should_close = False
    if clip is None:
        clip = VideoFileClip(video_path)
        should_close = True

    try:
        audio = clip.audio
        if audio is None:
            print("⚠️ 视频没有音轨，跳过高光检测")
            return []

        # 低配优化：长视频降低采样率，避免内存爆
        video_duration = clip.duration
        fps = 5
        if video_duration > MAX_AUDIO_MINUTES * 60:
            fps = 2  # 超长视频降采样到2fps，内存占用减少60%
            print(f"  视频较长（{video_duration/60:.0f}分钟），已降低音频采样率以节省内存")

        print(f"  正在提取音频数据（采样率 {fps}fps）...", flush=True)
        audio_data = audio.to_soundarray(fps=fps)

        # 立即释放音频对象，节省内存
        del audio
        gc.collect()

        volume = np.sqrt(np.mean(audio_data**2, axis=1))
        del audio_data
        gc.collect()

        avg_volume = np.mean(volume)
        if avg_volume == 0:
            print("⚠️ 音量为零，跳过高光检测")
            return []

        # 找到高光区域
        highlight_mask = volume > (avg_volume * HIGHLIGHT_THRESHOLD)
        highlights = []
        current_start = None

        for i in range(len(highlight_mask)):
            if highlight_mask[i] and current_start is None:
                current_start = i / fps
            elif not highlight_mask[i] and current_start is not None:
                highlights.append((current_start, i / fps))
                current_start = None

        if current_start is not None:
            highlights.append((current_start, len(volume) / fps))

        # 合并相邻片段 + 过滤太短的
        final_highlights = []
        for start, end in highlights:
            padded_start = max(0, start - HIGHLIGHT_PADDING)
            padded_end = min(clip.duration, end + HIGHLIGHT_PADDING)

            if not final_highlights:
                final_highlights.append([padded_start, padded_end])
            else:
                last_start, last_end = final_highlights[-1]
                if padded_start <= last_end + 0.5:
                    final_highlights[-1][1] = max(last_end, padded_end)
                else:
                    final_highlights.append([padded_start, padded_end])

        final_highlights = [
            (round(s, 2), round(e, 2))
            for s, e in final_highlights
            if e - s >= HIGHLIGHT_MIN_LEN
        ]

        # 保存结果
        highlight_file = os.path.join(output_dir, "高光片段.txt")
        with open(highlight_file, "w", encoding="utf-8") as f:
            f.write(f"视频总时长：{clip.duration:.2f}秒\n")
            f.write(f"共检测到 {len(final_highlights)} 个高光片段：\n\n")
            for i, (s, e) in enumerate(final_highlights, 1):
                f.write(f"高光{i}：{s:.2f}秒 - {e:.2f}秒（时长{e-s:.1f}秒）\n")

        print(f"✅ 高光检测完成！共找到 {len(final_highlights)} 个高光")
        return final_highlights

    finally:
        if should_close:
            clip.close()


def generate_capcut_project(video_path, srt_file, highlights, output_dir, clip=None):
    """生成剪映草稿"""
    print("\n【3/4】正在生成剪映草稿...")

    video_name = os.path.splitext(os.path.basename(video_path))[0]
    draft_dir = os.path.join(output_dir, f"剪映草稿_{video_name}")
    os.makedirs(draft_dir, exist_ok=True)

    # 复制文件到草稿文件夹
    video_ext = os.path.splitext(video_path)[1]
    draft_video = os.path.join(draft_dir, f"原视频{video_ext}")
    shutil.copy2(video_path, draft_video)

    if srt_file and os.path.isfile(srt_file):
        draft_srt = os.path.join(draft_dir, "字幕.srt")
        shutil.copy2(srt_file, draft_srt)

    # 获取视频时长
    should_close = False
    if clip is None:
        clip = VideoFileClip(video_path)
        should_close = True

    try:
        clip_duration_us = int(clip.duration * 1000000)

        # 生成剪映元数据
        draft_meta = {
            "draft_id": f"auto_{int(time.time()*1000)}",
            "draft_name": f"粗剪_{video_name}",
            "create_time": int(time.time()*1000),
            "modify_time": int(time.time()*1000),
            "width": VIDEO_WIDTH,
            "height": VIDEO_HEIGHT,
            "fps": VIDEO_FPS
        }

        with open(os.path.join(draft_dir, "draft_meta.json"), "w", encoding="utf-8") as f:
            json.dump(draft_meta, f, ensure_ascii=False, indent=2)

        # 生成剪映内容
        video_segments = [{
            "id": "main_video",
            "material_id": "video_1",
            "start_time": 0,
            "end_time": clip_duration_us,
            "source_start_time": 0,
            "source_end_time": clip_duration_us,
            "speed": 1.0
        }]

        marker_segments = []
        for i, (s, e) in enumerate(highlights, 1):
            marker_segments.append({
                "id": f"highlight_{i}",
                "start_time": int(s * 1000000),
                "end_time": int(e * 1000000),
                "name": f"高光{i}",
                "color": "#FF5252"
            })

        draft_content = {
            "id": draft_meta["draft_id"],
            "name": draft_meta["draft_name"],
            "width": VIDEO_WIDTH,
            "height": VIDEO_HEIGHT,
            "fps": VIDEO_FPS,
            "tracks": [
                {
                    "id": "video_track",
                    "type": "video",
                    "segments": video_segments
                },
                {
                    "id": "highlight_track",
                    "type": "marker",
                    "segments": marker_segments
                }
            ],
            "materials": {
                "videos": [{
                    "id": "video_1",
                    "path": draft_video,
                    "duration": clip_duration_us,
                    "width": VIDEO_WIDTH,
                    "height": VIDEO_HEIGHT,
                    "fps": VIDEO_FPS
                }]
            }
        }

        with open(os.path.join(draft_dir, "draft_content.json"), "w", encoding="utf-8") as f:
            json.dump(draft_content, f, ensure_ascii=False, indent=2)

        print(f"✅ 剪映草稿生成完成！")
        print(f"  使用方法：剪映 → 文件 → 打开草稿 → 选择这个文件夹")
        return draft_dir

    finally:
        if should_close:
            clip.close()


def main():
    # 配置 ffmpeg
    has_ffmpeg = _setup_ffmpeg()
    if not has_ffmpeg:
        print("⚠️ 未检测到 ffmpeg，部分功能可能异常")
        print("  解决：下载 ffmpeg.exe 放到程序同目录下")
        print("  下载地址：https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip")

    print("\n" + "=" * 60)
    print("🎬 影视解说粗剪助手 v2.2 低配适配版（无登录）")
    print("=" * 60)
    print(f"配置：模型={WHISPER_MODEL} | 线程={CPU_THREADS} | 量化={COMPUTE_TYPE}")
    print("功能：自动提取台词 | 自动检测高光 | 自动生成剪映草稿")
    print("=" * 60)

    # 选择视频
    video_path = select_video()
    if not video_path:
        print("❌ 未选择视频，程序退出")
        input("\n按回车键关闭...")
        return

    file_size_mb = os.path.getsize(video_path) / (1024 * 1024)
    print(f"\n已选择视频：{os.path.basename(video_path)}（{file_size_mb:.0f}MB）")

    # 大文件警告
    if file_size_mb > 2000:
        print("⚠️ 视频文件较大（超过2GB），8GB内存可能不够用")
        print("  建议：先处理较短的视频片段（1小时以内）")

    # 创建输出文件夹
    video_dir = os.path.dirname(video_path)
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    output_dir = os.path.join(video_dir, f"粗剪结果_{video_name}")
    os.makedirs(output_dir, exist_ok=True)

    # 只打开一次视频，全程复用
    clip = None
    try:
        clip = VideoFileClip(video_path)
        print(f"视频时长：{clip.duration:.1f}秒（{clip.duration/60:.1f}分钟）")

        # 执行所有处理步骤
        srt_file = extract_subtitles(video_path, output_dir)
        highlights = detect_highlights(video_path, output_dir, clip=clip)
        generate_capcut_project(video_path, srt_file, highlights, output_dir, clip=clip)

        print("\n" + "=" * 60)
        print("🎉 全部处理完成！")
        print("=" * 60)
        print(f"所有结果保存在：{output_dir}")
        print("\n下一步：")
        print("1. 打开「台词稿.txt」写解说文案")
        print("2. 打开剪映导入「剪映草稿」文件夹")
        print("3. 根据高光标记精剪精彩片段")

    except MemoryError:
        print("\n❌ 内存不足！8GB内存处理大视频可能会撑爆")
        print("解决方案：")
        print(" 1. 关闭其他程序释放内存")
        print(" 2. 处理较短的视频（30分钟以内）")
        print(" 3. 把 WHISPER_MODEL 改成 'tiny'")

    except ModuleNotFoundError as e:
        print(f"\n❌ 缺少依赖库：{e}")
        print("解决：在命令行运行 pip install " + str(e).split("'")[-1])

    except FileNotFoundError as e:
        print(f"\n❌ 文件未找到：{e}")
        print("解决：检查视频文件路径是否包含中文或特殊字符")

    except Exception as e:
        print(f"\n❌ 程序出错：{str(e)}")
        print(f"错误类型：{type(e).__name__}")
        print("\n请把上面所有文字截图发给我，我来帮你修复！")

    finally:
        if clip is not None:
            clip.close()
        gc.collect()

    input("\n按回车键关闭程序...")


if __name__ == "__main__":
    main()
