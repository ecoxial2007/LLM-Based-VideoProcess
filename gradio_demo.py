import os
import json
import argparse
import gradio as gr
from pathlib import Path

# 假设以下函数都已经在你项目的其他模块里定义好

from utils import create_directories, get_video_name, save_timestamps
from utils.asr_extract_audio import extract_audio, audio_to_text
from utils.gpt_rewrite import merge_asr_ocr
from utils.frame_cluster import process_frames, get_video_duration, extract_frames
from utils.ocr_extract_ppt import frame2txt

##############################################################################
# 一些辅助函数
##############################################################################

def write_log(log_path, message):
    """
    将日志写到 log_path，并返回完整的日志内容（以便在 Gradio 界面上显示）。
    """
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(message + "\n")
    # 返回当前的全部日志文本
    with open(log_path, "r", encoding="utf-8") as f:
        return f.read()

def init_pipeline(file, output_dir, interval):
    """
    初始化整个流程：
    1. 解析上传文件，确定视频名、视频路径
    2. 创建输出目录，并写一个空日志文件
    3. 返回必要的状态信息供后续步骤使用
    """
    # 1) 文件信息
    input_video_path = Path(file.name)
    video_name = get_video_name(file.name)

    # 2) 确保输出目录存在，并创建 audio / frame 子目录
    output_dir = Path(output_dir, video_name)
    output_dir.mkdir(parents=True, exist_ok=True)
    audio_dir, frame_dir = create_directories(output_dir)

    # 3) 初始化日志
    log_path = output_dir / "pipeline_log.txt"
    if log_path.exists():
        log_path.unlink()  # 若已存在，先删掉
    log_text = write_log(str(log_path), f"初始化流程: 视频名={video_name}")

    # 4) 返回给 Gradio 作为后续步骤的输入
    return {
        "video_name": video_name,
        "input_video_path": str(input_video_path),
        "output_dir": str(output_dir),
        "audio_dir": str(audio_dir),
        "frame_dir": str(frame_dir),
        "interval": interval,
        "log_path": str(log_path),
        "timestamps_json": str(output_dir / f"{video_name}_timestamps.json"),
        "ocr_json": str(output_dir / f"{video_name}_ocr.json"),
        "asr_json": str(output_dir / f"{video_name}_asr.json"),
        "gpt_json": str(output_dir / f"{video_name}_gpt.json")
    }, log_text

def step_extract_audio(state):
    """
    第一步：提取音频
    """
    video_name = state["video_name"]
    input_video = Path(state["input_video_path"])
    audio_dir = Path(state["audio_dir"])
    log_path = state["log_path"]


    output_wav = audio_dir / f"{video_name}.wav"
    extract_audio(input_video, output_wav)
    result_dict, output_asr = audio_to_text(str(output_wav))
    state["asr_json"] = output_asr

    msg = f"[提取音频] 已保存到: {output_wav}\n"+f"[转录文本] 已保存到: {output_asr}"
    # 写日志并返回最新日志
    updated_log = write_log(log_path, msg)

    return result_dict, updated_log

def step_extract_frames(state):
    """
    第二步：抽帧
    """
    input_video = Path(state["input_video_path"])
    frame_dir = Path(state["frame_dir"])
    interval = state["interval"]
    log_path = state["log_path"]
    video_name = state["video_name"]

    # 获取视频时长
    duration = get_video_duration(input_video)
    # 抽帧: 返回 [{"time": 秒数, "path": 帧文件路径}, ...]
    timestamps = extract_frames(input_video, frame_dir, interval, duration)

    # 保存到 JSON（可选）
    json_path = Path(state["timestamps_json"])
    save_timestamps(timestamps, json_path)

    msg = f"[抽帧] 抽取了 {len(timestamps)} 帧，已保存到: {frame_dir}"
    updated_log = write_log(log_path, msg)
    return timestamps, updated_log

def step_process_frames(state, timestamps):
    """
    第三步：去重 / 聚类
    """
    log_path = state["log_path"]
    # 所有帧文件路径

    # 去重后保留的帧路径
    deduped_frame_paths = process_frames(state)
    msg = f"[去重] 去重后剩余 {len(deduped_frame_paths)} 帧"
    updated_log = write_log(log_path, msg)

    # 过滤出与去重后帧路径相对应的时间戳
    deduped_frame_paths = [os.path.split(path)[-1] for path in deduped_frame_paths]
    deduped_timestamps = [item for item in timestamps if item["path"] in deduped_frame_paths]

    return deduped_timestamps, updated_log

def step_ocr_extract(state, deduped_timestamps):
    """
    第四步：OCR 文字提取
    """
    log_path = state["log_path"]
    video_name = state["video_name"]
    output_dir = Path(state["output_dir"])
    ocr_json_path = Path(state["ocr_json"])

    # 假设 frame2txt(frame_path) 返回该帧中的文字
    result_dict = {}
    for item in deduped_timestamps:
        frame_file = item["path"]
        t = item["timestamp"]
        text = frame2txt(frame_file, state)
        result_dict[t] = text

    # 写入 JSON
    with open(ocr_json_path, "w", encoding="utf-8") as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=4)

    msg = f"[OCR] 已提取文本并保存到: {ocr_json_path}"
    updated_log = write_log(log_path, msg)
    return result_dict, updated_log

def step_gpt_rewrite(state):
    """
    第四步：OCR 文字提取
    """
    log_path = state["log_path"]
    ocr_json_path = Path(state["ocr_json"])
    asr_json_path = Path(state["asr_json"])
    gpt_json_path = Path(state["gpt_json"])

    # 读取 OCR JSON 文件
    with open(ocr_json_path, 'r') as ocr_file:
        ocr_data = json.load(ocr_file)

    # 读取 ASR JSON 文件
    with open(asr_json_path, 'r') as asr_file:
        asr_data = json.load(asr_file)

    result_dict = merge_asr_ocr(asr_data, ocr_data)

    # 写入 JSON
    with open(gpt_json_path, "w", encoding="utf-8") as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=4)

    msg = f"[GPT] 重写文本并保存到: {gpt_json_path}"
    updated_log = write_log(log_path, msg)
    return result_dict, updated_log

##############################################################################
# Gradio 主函数
##############################################################################




def parse_args():
    parser = argparse.ArgumentParser(description='视频处理工具')
    parser.add_argument('--output_dir', type=str, help='输出目录路径', default='./temp')
    parser.add_argument('--interval', type=int, default=10, help='每隔N秒提取一帧')
    return parser.parse_args()



def on_init_pipeline(file, out_dir, itv):
    """
    初始化流程，创建目录、写空日志等
    """
    if file is None:
        return {}, "请先上传文件！"
    st, log_text = init_pipeline(file, out_dir, itv)
    return st, log_text

def main():
    args = parse_args()
    default_output_dir = args.output_dir
    default_interval = args.interval

    with gr.Blocks() as demo:
        gr.Markdown("# 视频处理工具：分步操作")

        # 在同一个 Row 中，左侧放置「上传文件、参数、按钮」，右侧放置「日志+结果」
        with gr.Row():
            with gr.Column():
                # --------------- 左侧：输入和按钮 ---------------
                video_file = gr.File(label="上传 MP4 文件")
                output_dir = gr.Textbox(label="输出目录", value=default_output_dir)
                interval = gr.Number(label="抽帧间隔(秒)", value=default_interval)


                state_data = gr.State()# 用于保存全局状态的对象
                timestamps_state = gr.State()# 抽帧得到的 timestamps
                deduped_state = gr.State()# 去重后得到的 deduped_timestamps



                init_btn = gr.Button("初始化")
                extract_audio_btn = gr.Button("第1步：音频转录")
                extract_frames_btn = gr.Button("第2步：视频帧提取")
                process_frames_btn = gr.Button("第3步：聚类去重")
                ocr_extract_btn = gr.Button("第4步：OCR 提取")
                gpt_rewrite_btn = gr.Button("第5步：GPT 改写")

                # 右侧：日志输出
            with gr.Column():
                # 在这里定义真正的日志组件对象
                log_display = gr.Textbox(
                    label="处理日志",
                    interactive=False,
                    lines=6,
                    max_lines=100,
                    elem_id="log_display"  # 可有可无
                )
                # 第4步 OCR 的最终结果 (字典形式)，可放在右侧一起展示，这里为了演示，先定义在这儿
                ocr_result_box = gr.Textbox(label="输出结果",
                                            interactive=False,
                                            lines=12,
                                            max_lines=100)

                # ========== 按钮功能绑定 ==========
                # 1) 初始化

            def on_init_pipeline(file, out_dir, itv):
                st, logs = init_pipeline(file, out_dir, itv)
                return st, logs

            init_btn.click(
                fn=on_init_pipeline,
                inputs=[video_file, output_dir, interval],
                outputs=[state_data, log_display]
            )

            # 2) 提取音频
            extract_audio_btn.click(
                fn=step_extract_audio,
                inputs=state_data,
                outputs=[ocr_result_box, log_display]
            )

            # 3) 抽帧
            def on_extract_frames(st):
                ts, logs = step_extract_frames(st)
                return ts, logs

            extract_frames_btn.click(
                fn=on_extract_frames,
                inputs=state_data,
                outputs=[timestamps_state, log_display]
            )

            # 4) 去重聚类
            def on_process_frames(st, ts):
                deduped_ts, logs = step_process_frames(st, ts)
                return deduped_ts, logs

            process_frames_btn.click(
                fn=on_process_frames,
                inputs=[state_data, timestamps_state],
                outputs=[deduped_state, log_display]
            )

            # 5) OCR 提取
            def on_ocr_extract(st, dd_ts):
                result_dict, logs = step_ocr_extract(st, dd_ts)
                # 转 JSON 方便显示
                result_json = json.dumps(result_dict, ensure_ascii=False, indent=4)
                return result_json, logs

            ocr_extract_btn.click(
                fn=on_ocr_extract,
                inputs=[state_data, deduped_state],
                outputs=[ocr_result_box, log_display]
            )

            # 6) GPT 改写
            def on_gpt_rewrite(st):
                result_dict, logs = step_gpt_rewrite(st)
                # 转 JSON 方便显示
                result_json = json.dumps(result_dict, ensure_ascii=False, indent=4)
                return result_json, logs
            gpt_rewrite_btn.click(
                fn=on_gpt_rewrite,
                inputs=state_data,
                outputs=[ocr_result_box, log_display]
            )

            # 启动 Gradio
            demo.launch()

if __name__ == "__main__":
    main()