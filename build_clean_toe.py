import os
import struct
import shutil
import subprocess
from pathlib import Path
import tempfile
import argparse
import re
from bridge_protocol import OUTPUT_PRESETS, UPLOAD_ID_PREFIX, UPLOAD_ID_BYTES, UPLOAD_ID_HEADER_SIZE

WEBRTC_CODE = (Path(__file__).resolve().parent / 'td_webrtc_callbacks.py').read_text(encoding='utf-8')
UPLOAD_ID_CONSTANTS = (f'UPLOAD_ID_PREFIX = {UPLOAD_ID_PREFIX!r}\n'
                       f'UPLOAD_ID_BYTES = {UPLOAD_ID_BYTES}\n'
                       f'UPLOAD_ID_HEADER_SIZE = {UPLOAD_ID_HEADER_SIZE}\n')


def resolution_parameter():
    presets = (*OUTPUT_PRESETS, ('1280x720', '1280 x 720 (Waypoint only)', 1280, 720),
               ('832x480', '832 x 480 (Krea only)', 832, 480),
               ('768x512', '768 x 512 (LTX only)', 768, 512))
    options = ' '.join(f'{value} "{label}"' for value, label, _, _ in presets)
    return ('772804879 Resolution "Output Resolution / Ratio" 1 1 0 0 1 1 1 2 0 "" "" '
            f'StreamDiffusion 4097 {len(presets)} {options} 5')

SCRIPT_RECEIVER_CODE = '''import cv2
import numpy as np

# me - this DAT
# scriptOp - the OP which is cooking
decoded_bytes = None
decoded_frame = None

def onSetupParameters(scriptOp):
    return

def onPulse(par):
    return

def onCook(scriptOp):
    global decoded_bytes, decoded_frame
    p_mode = getattr(parent().par, 'Displaymode', None)
    disp_mode = str(p_mode.eval()) if p_mode is not None else 'ai'
    # Fetch latest reassembled frame from parent component storage
    data = parent().fetch('last_frame_bytes', None)
    rtc_video = op('webrtc_video') if parent().fetch('rtc_video_active', False) else None
    if not data:
        for name in ['websocket1_callbacks', 'websocket1_callbacks1']:
            cb = op(name)
            if cb and hasattr(cb.module, 'last_frame_bytes') and cb.module.last_frame_bytes:
                data = cb.module.last_frame_bytes
                break
    
    if not data and not rtc_video and disp_mode != 'input':
        return
        
    try:
        if data and disp_mode != 'input' and data is not decoded_bytes:
            decoded_frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            decoded_bytes = data
        ai_bgr = decoded_frame if data and disp_mode != 'input' else None
        if rtc_video and disp_mode != 'input':
            arr = rtc_video.numpyArray()
            if arr is not None:
                rgb = (np.clip(arr[::-1, :, :3], 0, 1) * 255).astype(np.uint8)
                ai_bgr = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)
        if ai_bgr is None and disp_mode != 'input':
            return
            
        h, w = ai_bgr.shape[:2] if ai_bgr is not None else (None, None)
        
        final_bgr = ai_bgr
        
        if disp_mode in ('sidebyside', 'wipe', 'input'):
            cam = op('null_cam')
            cam_bgr = None
            if cam:
                cam_arr = cam.numpyArray()
                if cam_arr is not None:
                    c_rgb = (np.clip(cam_arr[:, :, :3], 0.0, 1.0) * 255).astype(np.uint8)
                    cam_bgr = cv2.cvtColor(c_rgb, cv2.COLOR_RGB2BGR)
                    cam_bgr = cv2.flip(cam_bgr, 0)
                    if h is None:
                        h, w = cam_bgr.shape[:2]
                    if cam_bgr.shape[:2] != (h, w):
                        cam_bgr = cv2.resize(cam_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
            
            if cam_bgr is not None:
                if disp_mode == 'input':
                    final_bgr = cam_bgr
                elif disp_mode == 'sidebyside':
                    sep = np.zeros((h, 4, 3), dtype=np.uint8)
                    sep[:, :] = (0, 230, 255)  # Cyan/Yellow separator line
                    final_bgr = np.hstack([cam_bgr, sep, ai_bgr])
                elif disp_mode == 'wipe':
                    mid = w // 2
                    wipe_img = np.empty_like(ai_bgr)
                    wipe_img[:, :mid] = cam_bgr[:, :mid]
                    wipe_img[:, mid:] = ai_bgr[:, mid:]
                    wipe_img[:, max(0, mid-1):min(w, mid+2)] = (0, 230, 255)
                    final_bgr = wipe_img
        
        if final_bgr is None:
            return
        out_h, out_w = final_bgr.shape[:2]
        if scriptOp.par.resolutionw.eval() != out_w:
            scriptOp.par.resolutionw = out_w
        if scriptOp.par.resolutionh.eval() != out_h:
            scriptOp.par.resolutionh = out_h
            
        rgba = cv2.cvtColor(final_bgr, cv2.COLOR_BGR2RGBA)
        rgba_flipped = np.ascontiguousarray(np.flipud(rgba))
        scriptOp.copyNumpyArray(rgba_flipped)
    except Exception as e:
        print('[StreamDiffusion] Error in script_receiver onCook:', e)
'''

WEBSOCKET_CODE = UPLOAD_ID_CONSTANTS + '''import json
import time

# me - this DAT
# dat - the OP which is cooking

current_frame_id = -1
frame_chunks = {}
total_received = 0
last_frame_bytes = None
last_fps_time = time.perf_counter()
fps_frame_count = 0
last_error = None
current_chunk_count = 0
frame_started = 0.0

def reset_display_acks():
    parent().store('frame_ack_supported', False)
    parent().store('cumulative_frame_ack', False)
    parent().store('pending_frame_acks', [])
    parent().store('retry_frame_acks', [])

def reset_uploads():
    parent().store('upload_send_times', {})
    parent().store('upload_rtt', 0.0)
    parent().store('upload_processing', 0.0)
    parent().store('last_send_time', 0.0)
    parent().store('can_send', True)
    readout = getattr(parent().par, 'Frametime', None)
    if readout is not None:
        readout.val = '-- ms'

def onConnect(dat):
    global last_fps_time, fps_frame_count, last_error
    # Native WebSocket DATs can deliver welcome before invoking onConnect.
    # Preserve that handshake, including frame credits already queued for ACK.
    if not parent().fetch('handshake_complete', False):
        last_error = None
        last_fps_time = time.perf_counter()
        fps_frame_count = 0
        p_status = getattr(parent().par, 'Status', None)
        if p_status is not None:
            p_status.val = 'Connected (Waiting for server)'
        reset_uploads()
        parent().store('server_ready', False)
        parent().store('handshake_complete', False)
        reset_display_acks()
        parent().store('last_ping_time', 0.0)
    parent().store('connected', True)
    parent().store('last_frame_receive', time.perf_counter())
    print('[StreamDiffusion] WebSocket connected to server.')

def onDisconnect(dat):
    rtc_callbacks = op('webrtc_callbacks')
    if rtc_callbacks and hasattr(rtc_callbacks, 'module'):
        rtc_callbacks.module.reset()
        rtc_callbacks.module.info('Disconnected')
    p_status = getattr(parent().par, 'Status', None)
    if p_status is not None:
        p_status.val = last_error or 'Disconnected'
    parent().store('connected', False)
    parent().store('resolution_locked', False)
    parent().store('server_ready', False)
    parent().store('handshake_complete', False)
    parent().store('world_phase', None)
    parent().store('world_status', '')
    reset_display_acks()
    parent().store('upload_id_echo', False)
    parent().store('upload_min_period', 0.0)
    reset_uploads()
    parent().store('display_pending', False)
    probe = op('latency_ws')
    if probe:
        probe.par.active = False
    p_eng = getattr(parent().par, 'Engine', None)
    if p_eng is not None:
        p_eng.val = '--'
    p_fps = getattr(parent().par, 'Fps', None)
    if p_fps is not None:
        p_fps.val = '0.0 FPS'
    p_gpu = getattr(parent().par, 'Gputime', None)
    if p_gpu is not None:
        p_gpu.val = '-- ms'
    for name in ('Ping', 'Streamrtt'):
        p_ping = getattr(parent().par, name, None)
        if p_ping is not None:
            p_ping.val = '-- ms'
    p_vram = getattr(parent().par, 'Vram', None)
    if p_vram is not None:
        p_vram.val = '--'
    p_temp = getattr(parent().par, 'Gputemp', None)
    if p_temp is not None:
        p_temp.val = '--'
    for name in ['Servertime', 'Deliverytime', 'Cooktime', 'Streamwait']:
        par = getattr(parent().par, name, None)
        if par is not None:
            par.val = '-- ms'
    p_size = getattr(parent().par, 'Framesize', None)
    if p_size is not None:
        p_size.val = '-- KB'
    print('[StreamDiffusion] WebSocket Disconnected.')
    global current_frame_id, frame_chunks
    current_frame_id = -1
    frame_chunks.clear()

def onReceivePing(dat, contents):
    dat.sendPong(contents)

def onReceivePong(dat, contents):
    return

def onReceiveText(dat, rowIndex, message):
    global last_error
    try:
        data = json.loads(message)
        if not isinstance(data, dict):
            return
        msg_type = data.get('type', '')
        if msg_type in ('rtc_offer', 'rtc_closed', 'rtc_state'):
            callback = op('webrtc_callbacks')
            if callback and hasattr(callback, 'module'):
                callback.module.handle(data)
            return
        if data.get('video_transport') == 'webrtc':
            if data.get('rtc_submitted', 0) > 0 and parent().fetch('rtc_submitted_at', None) is None:
                parent().store('rtc_submitted_at', time.perf_counter())
            for field in ('frame_bytes', 'delivery_ms', 'display_ms', 'credit_wait_ms'):
                data.pop(field, None)
            for name, value in (('Framesize', 'RTP video'), ('Deliverytime', '-- ms'),
                                ('Cooktime', '-- ms'), ('Streamwait', '-- ms'), ('Frametime', '-- ms')):
                par = getattr(parent().par, name, None)
                if par is not None:
                    par.val = value
        elif data.get('image_codec') in ('jpeg', 'webp'):
            readout = getattr(parent().par, 'Transportstate', None)
            if readout is not None:
                readout.val = 'WebSocket ' + data['image_codec'].upper()
        if msg_type == 'welcome' and data.get('protocol') != 1:
            last_error = 'Bridge versions differ: update the server and TouchDesigner component'
            parent().store('server_ready', False)
            p_status = getattr(parent().par, 'Status', None)
            if p_status is not None:
                p_status.val = last_error
            p_connect = getattr(parent().par, 'Connect', None)
            if p_connect is not None:
                p_connect.val = False
            print('[StreamDiffusion]', last_error)
            return
        if msg_type == 'auth_required':
            token_par = getattr(parent().par, 'Accesstoken', None)
            token = str(token_par.eval()).strip() if token_par is not None else ''
            if token:
                dat.sendText(json.dumps({'type': 'auth', 'token': token}))
            else:
                last_error = 'Enter the Workstation Access Token, then reconnect'
                parent().par.Status = last_error
                parent().par.Connect = False
            return
        if msg_type == 'error':
            last_error = str(data.get('status', 'Server error'))
            parent().store('server_ready', bool(data.get('ready', False)))
            if data.get('ready') and 'width' in data and 'height' in data:
                width, height = int(data['width']), int(data['height'])
                p_resolution = getattr(parent().par, 'Resolution', None)
                if p_resolution is not None:
                    p_resolution.val = str(width) if width == height else f"{width}x{height}"
                p_mode = getattr(parent().par, 'Mode', None)
                if p_mode is not None and data.get('mode') in ('txt2img', 'img2img', 'world', 'krea', 'ltx'):
                    p_mode.val = data['mode']
            print('[StreamDiffusion]', last_error)
            if data.get('code') == 'unauthorized':
                parent().par.Connect = False
        elif msg_type in ('welcome', 'configured'):
            actual = (data.get('mode'), data.get('width'), data.get('height'))
            if msg_type == 'welcome':
                supported = data.get('supported_modes', ['txt2img', 'img2img'])
                parent().store('supported_modes', supported)
                parent().store('server_backend', data.get('backend', 'sd-turbo'))
                parent().store('world_prompt_seeding', bool(data.get('world_prompt_seeding', False)))
                mode_par = getattr(parent().par, 'Mode', None)
                if mode_par is not None and (data.get('backend') == 'waypoint' or mode_par.eval() not in supported):
                    mode_par.val = data.get('mode', supported[0])
                    parent().store('requested_configuration', actual)
            requested = parent().fetch('requested_configuration', actual)
            ready = bool(data.get('ready', True)) and actual == requested
            parent().store('server_ready', ready)
            if ready:
                last_error = None
        elif msg_type == 'status' and str(data.get('status', '')).startswith('Loading'):
            parent().store('server_ready', False)
        if msg_type == 'pong' and isinstance(data.get('sent_at'), (int, float)):
            p_ping = getattr(parent().par, 'Streamrtt', None)
            if p_ping is not None:
                p_ping.val = f"{(time.perf_counter() - data['sent_at']) * 1000:.1f} ms"
        
        if 'engine' in data:
            p_eng = getattr(parent().par, 'Engine', None)
            if p_eng is not None:
                p_eng.val = data['engine']
        if 'model' in data:
            p_model = getattr(parent().par, 'Modelname', None)
            if p_model is not None:
                p_model.val = str(data['model'])

        if msg_type == 'welcome':
            parent().store('connected', True)
            parent().store('handshake_complete', True)
            reset_display_acks()
            parent().store('frame_ack_supported', bool(data.get('frame_ack', False)))
            parent().store('cumulative_frame_ack', data.get('cumulative_frame_ack') is True)
            parent().store('upload_id_echo', data.get('upload_id_echo') is True)
            fps = data.get('max_stream_fps')
            paced = (data.get('upload_id_echo') is True and data.get('frame_ack') is True
                     and type(fps) in (float, int) and 1 <= fps <= 120)
            parent().store('upload_min_period', 1.0 / fps if paced else 0.0)
            reset_uploads()
            parent().store('video_transports', data.get('video_transports', ['websocket']))
            parent().store('video_quality_profiles', data.get('video_quality_profiles', ['fast', 'balanced', 'detail']))
            parent().store('image_codecs', data.get('image_codecs', ['jpeg']))
            parent().store('resolution_locked', bool(data.get('resolution_locked', False)))
            if 'width' in data and 'height' in data:
                width, height = int(data['width']), int(data['height'])
                parent().store('server_resolution', (width, height))
                p_resolution = getattr(parent().par, 'Resolution', None)
                if p_resolution is not None:
                    p_resolution.val = str(width) if width == height else f'{width}x{height}'
            probe = op('latency_ws')
            if probe:
                probe.par.active = bool(data.get('latency_probe', False))
            send_client_options()
            send_control(force=True)
            vram = data.get('vram', '--')
            temp = data.get('temp', '--')
            p_vram = getattr(parent().par, 'Vram', None)
            if p_vram is not None and vram != '--':
                p_vram.val = vram
            p_temp = getattr(parent().par, 'Gputemp', None)
            if p_temp is not None and temp != '--':
                p_temp.val = temp
            eng = data.get('engine', 'PyTorch')
            print(f"[StreamDiffusion] Handshake received. Engine: {eng}, VRAM: {vram}, Temp: {temp}")
            if data.get('world_seed_required'):
                parent().par.Status = 'Connected; seed a scene image on the World page'
            
        if 'status' in data:
            p_status = getattr(parent().par, 'Status', None)
            if p_status is not None:
                p_status.val = data['status']

        if 'world_phase' in data:
            parent().store('world_phase', data['world_phase'])
            parent().store('world_status', str(data.get('world_status', '')))
            if data['world_phase'] != 'streaming' and data.get('world_status'):
                parent().par.Status = data['world_status']
        if 'ltx_clip' in data:
            info = getattr(parent().par, 'Ltxinfo', None)
            if info is not None:
                info.val = f"Clip {data['ltx_clip']} | {data.get('ltx_queued_frames', 0)} queued | seed {data.get('ltx_seed', '--')} | {data.get('ltx_generation_ms', 0)/1000:.1f}s"
            speed = getattr(parent().par, 'Ltxspeed', None)
            if speed is not None:
                speed.val = f"{data.get('ltx_generated_fps', 0):.2f} new FPS | prompt cache {'hit' if data.get('ltx_prompt_cache_hit') else 'miss'}"
            playback = getattr(parent().par, 'Ltxplayback', None)
            if playback is not None:
                playback.val = ('New prompt loading; old clips discarded' if data.get('ltx_prompt_pending') else
                                f"{data.get('ltx_playback_fps', 0):.2f} FPS | " +
                                ('preparing lookahead' if data.get('world_phase') == 'buffering' else
                                 'rendering ahead' if data.get('ltx_rendering') else 'buffer ready'))
            if msg_type == 'welcome':
                for par_name, field in (('Ltxcontinuous', 'ltx_continuous'), ('Ltxchain', 'ltx_continue_scene')):
                    target = getattr(parent().par, par_name, None)
                    if target is not None and field in data:
                        target.val = bool(data[field])
                refresh = getattr(parent().par, 'Ltxrefresh', None)
                if refresh is not None and 'ltx_refresh_every' in data:
                    refresh.val = int(data['ltx_refresh_every'])
        if 'krea_block' in data:
            info = getattr(parent().par, 'Kreainfo', None)
            if info is not None:
                info.val = f"Clip {data.get('krea_clip', 0) + 1}, chunk {data['krea_block']}/{data.get('krea_clip_blocks', 64)}"
        if 'world_seed_count' in data:
            seed_info = getattr(parent().par, 'Worldseedinfo', None)
            if seed_info is not None:
                seed_info.val = ('Prompt seeds not enabled' if not data.get('world_prompt_seeding') else
                                 str(data.get('world_seed_error')) if data.get('world_seed_error') else
                                 f"{data.get('world_seed_model_label') or 'SD-Turbo'} seeds: {data['world_seed_count']} | last {data.get('world_seed_ms', 0):.0f} ms")
            if data.get('world_seed_error'):
                auto_par = getattr(parent().par, 'Worldautoseed', None)
                if auto_par is not None:
                    auto_par.val = False
                
        if 'inf_ms' in data:
            p_gpu = getattr(parent().par, 'Gputime', None)
            if p_gpu is not None:
                p_gpu.val = f"{data['inf_ms']:.1f} ms"
        if 'process_ms' in data:
            p_server = getattr(parent().par, 'Servertime', None)
            if p_server is not None:
                p_server.val = f"{data['process_ms']:.1f} ms"
            if (data.get('mode') == 'img2img' and data.get('video_transport') == 'websocket'
                    and 0 < data['process_ms'] <= 60000):
                parent().store('upload_processing', data['process_ms'] / 1000.0)
        for field, name, scale, unit in (
                ('frame_bytes', 'Framesize', 1000.0, 'KB'),
                ('delivery_ms', 'Deliverytime', 1.0, 'ms'),
                ('display_ms', 'Cooktime', 1.0, 'ms'),
                ('credit_wait_ms', 'Streamwait', 1.0, 'ms')):
            value = data.get(field)
            par = getattr(parent().par, name, None)
            if par is not None and isinstance(value, (int, float)):
                par.val = f'{value / scale:.1f} {unit}'
                
        if 'vram' in data:
            p_vram = getattr(parent().par, 'Vram', None)
            if p_vram is not None and data['vram'] != '--':
                p_vram.val = data['vram']
                
        if 'temp' in data:
            p_temp = getattr(parent().par, 'Gputemp', None)
            if p_temp is not None and data['temp'] != '--':
                p_temp.val = data['temp']
    except Exception:
        pass

def complete_upload(upload_id, now):
    mode = getattr(parent().par, 'Mode', None)
    if mode is None or mode.eval() != 'img2img' or parent().fetch('rtc_video_active', False):
        return None
    if not parent().fetch('upload_id_echo', False):
        return parent().fetch('last_send_time', 0.0) or None

    pending = parent().fetch('upload_send_times', {})
    sent_at = pending.get(upload_id)
    if sent_at is None:
        return None
    # The server processes inputs serially and replaces its waiting image.
    # A newer result retires skipped uploads too. Send order survives ID wrap.
    for key in list(pending):
        del pending[key]
        if key == upload_id:
            break
    parent().store('upload_send_times', pending)
    sample = now - sent_at
    if sample > 0:
        previous = parent().fetch('upload_rtt', 0.0)
        parent().store('upload_rtt', 0.75 * previous + 0.25 * sample if previous else sample)
    return sent_at

def onReceiveBinary(dat, contents):
    global current_frame_id, frame_chunks, total_received, last_frame_bytes
    global last_fps_time, fps_frame_count
    global current_chunk_count, frame_started
    
    if not contents or len(contents) < 4:
        return
        
    frame_id = contents[0]
    chunk_idx = contents[1]
    total_chunks = contents[2]
    chunk_data = contents[3:]
    if total_chunks == 0 or chunk_idx >= total_chunks:
        return
    
    now = time.perf_counter()
    # Frames arrive in order over TCP. A slow transfer must not lose its
    # assembly state: dropping it would also strand the server's ACK credit.
    if frame_id != current_frame_id:
        current_frame_id = frame_id
        frame_chunks = {}
        current_chunk_count = total_chunks
        frame_started = now
    if total_chunks != current_chunk_count or len(chunk_data) > 2048:
        frame_chunks.clear()
        current_frame_id = -1
        return
        
    frame_chunks[chunk_idx] = chunk_data
    
    if len(frame_chunks) == total_chunks:
        assembled = b"".join(frame_chunks[i] for i in range(total_chunks))
        upload_id = None
        if assembled.startswith(UPLOAD_ID_PREFIX) and len(assembled) > UPLOAD_ID_HEADER_SIZE:
            upload_id = int.from_bytes(assembled[len(UPLOAD_ID_PREFIX):UPLOAD_ID_HEADER_SIZE], 'big')
            assembled = assembled[UPLOAD_ID_HEADER_SIZE:]
        last_frame_bytes = assembled
        parent().store('last_frame_bytes', assembled)
        parent().store('display_pending', True)
        if parent().fetch('frame_ack_supported', False):
            pending = []
            if not parent().fetch('cumulative_frame_ack', False):
                pending = list(parent().fetch('pending_frame_acks', []))
            pending.append(frame_id)
            parent().store('pending_frame_acks', pending[-6:])
        parent().store('last_frame_receive', time.perf_counter())
        if parent().fetch('server_backend', '') == 'waypoint':
            parent().store('world_phase', 'streaming')
        
        total_received += 1
        fps_frame_count += 1
        
        now = time.perf_counter()
        sent_at = complete_upload(upload_id, now)
        if sent_at is not None or not parent().fetch('upload_min_period', 0.0):
            parent().store('can_send', True)
        p_frame = getattr(parent().par, 'Frametime', None)
        if p_frame is not None:
            p_frame.val = (f"{(now - sent_at) * 1000:.1f} ms"
                           if sent_at is not None and sent_at <= now else '-- ms')
            
        # Telemetry: Effective FPS
        elapsed = now - last_fps_time
        if elapsed >= 1.0:
            current_fps = fps_frame_count / elapsed
            p_fps = getattr(parent().par, 'Fps', None)
            if p_fps is not None:
                p_fps.val = f"{current_fps:.1f} FPS"
            p_status = getattr(parent().par, 'Status', None)
            if p_status is not None and parent().fetch('server_ready', True):
                p_status.val = f"Connected ({current_fps:.1f} FPS)"
            last_fps_time = now
            fps_frame_count = 0
        
        # The frame-start callback displays only the newest frame once per TD
        # frame, rather than decoding every buffered network frame immediately.
        frame_chunks.clear()

def send_client_options():
    if not parent().fetch('frame_ack_supported', False):
        return
    par = getattr(parent().par, 'Framewindow', None)
    window = int(par.eval()) if par is not None else 3
    quality_par = getattr(parent().par, 'Videoquality', None)
    quality = str(quality_par.eval()) if quality_par is not None else 'balanced'
    ws = op('websocket1')
    if ws:
        options = {'type': 'client_options', 'frame_ack': True,
                   'frame_window': window, 'video_quality': quality}
        if quality == 'compact':
            # Prove this TD OpenCV build can decode WebP before requesting it.
            supported = parent().fetch('webp_decode_supported', None)
            if supported is None:
                import cv2
                import numpy as np
                probe = bytes.fromhex('524946461e000000574542505650384c110000002f000000000750a82ad4b2ff8188e87f0000')
                try:
                    supported = cv2.imdecode(np.frombuffer(probe, np.uint8), cv2.IMREAD_COLOR) is not None
                except Exception:
                    supported = False
                parent().store('webp_decode_supported', supported)
            if (supported and 'webp' in parent().fetch('image_codecs', [])
                    and 'compact' in parent().fetch('video_quality_profiles', [])):
                options['image_codecs'] = ['jpeg', 'webp']
            else:
                options['video_quality'] = 'fast'
        transport_par = getattr(parent().par, 'Videotransport', None)
        if transport_par is not None:
            transport = str(transport_par.eval())
            options['video_transport'] = transport if transport in parent().fetch('video_transports', []) else 'websocket'
            readout = getattr(parent().par, 'Transportstate', None)
            if readout is not None and options['video_transport'] == 'websocket':
                readout.val = 'WebSocket video'
        ws.sendText(json.dumps(options))
        parent().store('upload_window', window)

def output_size():
    p_resolution = getattr(parent().par, 'Resolution', None)
    value = str(p_resolution.eval()) if p_resolution is not None else '512'
    dimensions = value.lower().split('x')
    return int(dimensions[0]), int(dimensions[-1])


def send_control(force=False, strength_override=None, world_reset=False, world_reseed=False, krea_reset=False, ltx_generate=False):
    if not parent().fetch('handshake_complete', True):
        return
    p = parent().par
    mode = str(p.Mode.eval()) if getattr(p, 'Mode', None) else 'txt2img'
    if mode not in parent().fetch('supported_modes', ['txt2img', 'img2img']):
        p.Status = 'Selected mode needs its matching server backend'
        return
    
    def parameter(name, default):
        value = getattr(p, name, default)
        return value.eval() if hasattr(value, 'eval') else value
    prompt_a = str(parameter('Prompta', parameter('Prompt', '')))
    prompt_b = str(parameter('Promptb', ''))
    blend_val = float(parameter('Promptblend', 0.0))
    neg_prompt = str(parameter('Negprompt', ''))
    
    if strength_override is not None:
        strength_val = float(strength_override)
    else:
        strength_val = float(p.Strength.eval()) if getattr(p, 'Strength', None) else 0.6
        
    seed_val = int(p.Seed.eval()) if getattr(p, 'Seed', None) else 42
    width, height = output_size()
    configuration = (mode, width, height)
    if configuration != parent().fetch('requested_configuration', None):
        parent().store('server_ready', False)
        parent().store('requested_configuration', configuration)
        reset_uploads()
    
    msg = {
        'type': 'control',
        'mode': mode,
        'prompt_a': prompt_a,
        'prompt_b': prompt_b,
        'blend': blend_val,
        'neg_prompt': neg_prompt,
        'strength': strength_val,
        'seed': seed_val,
        'force': force,
        'width': width,
        'height': height,
    }
    if mode == 'ltx':
        msg = {'type': 'control', 'mode': 'ltx', 'width': width, 'height': height,
               'prompt_a': prompt_a, 'seed': seed_val,
               'ltx_paused': bool(parameter('Ltxpaused', False)), 'ltx_generate': bool(ltx_generate),
               'ltx_continuous': bool(parameter('Ltxcontinuous', True)),
               'ltx_continue_scene': bool(parameter('Ltxchain', True)),
               'ltx_refresh_every': int(parameter('Ltxrefresh', 4))}
    elif mode == 'krea':
        msg = {'type': 'control', 'mode': 'krea', 'width': width, 'height': height,
               'prompt_a': prompt_a, 'seed': seed_val,
               'krea_paused': bool(parameter('Kreapaused', False)), 'krea_reset': bool(krea_reset)}
    elif mode == 'world':
        try:
            codes = str(p.Worldbuttons.eval()).replace(',', ' ').split()
            buttons = [int(code) for code in codes]
            if len(buttons) > 32 or any(not 0 <= code <= 255 for code in buttons):
                raise ValueError()
        except ValueError:
            p.Status = 'World Button Codes: use up to 32 integers from 0 to 255'
            return
        msg = {'type': 'control', 'mode': 'world', 'width': width, 'height': height,
               'world_buttons': buttons, 'world_mouse_x': float(p.Worldmousex.eval()),
               'world_mouse_y': float(p.Worldmousey.eval()), 'world_paused': bool(p.Worldpaused.eval()),
               'world_reset': bool(world_reset), 'seed': seed_val}
        source_par = getattr(p, 'Worldseedsource', None)
        source = str(source_par.eval()) if source_par is not None else 'input'
        if source == 'sdturbo' and not parent().fetch('world_prompt_seeding', False):
            p.Status = 'Enable prompt seeds in Waypoint server setup, then restart its server'
            return
        if parent().fetch('world_prompt_seeding', False):
            auto_par, interval_par = getattr(p, 'Worldautoseed', None), getattr(p, 'Worldseedinterval', None)
            msg.update(world_seed_source=source,
                       world_auto_seed=bool(auto_par.eval()) if auto_par is not None else True,
                       world_seed_interval=float(interval_par.eval()) if interval_par is not None else 5.0)
            if source == 'sdturbo':
                msg.update(prompt_a=prompt_a, prompt_b=prompt_b, blend=blend_val,
                           world_reseed=bool(world_reseed or (force and not world_reset)))
    ws = op('websocket1')
    if ws and ws.par.active.eval():
        try:
            ws.sendText(json.dumps(msg))
            if strength_override is None:
                print(f"[StreamDiffusion] Sent control: mode={mode}, output={msg['width']}x{msg['height']}, blend={blend_val:.2f}, seed={seed_val}")
        except Exception as e:
            print('[StreamDiffusion] Error sending control:', e)
    else:
        print(f"[StreamDiffusion] WebSocket offline, queued parameters.")
'''

LATENCY_CODE = '''import json
import time

def onConnect(dat):
    # probe_ready may also arrive before this callback in the native DAT.
    if not parent().fetch('probe_ready', False):
        parent().store('probe_waiting', False)
    parent().store('probe_sent_at', 0.0)

def onDisconnect(dat):
    parent().store('probe_ready', False)
    parent().store('probe_waiting', False)
    parent().store('probe_sent_at', 0.0)
    parent().par.Ping = '-- ms'

def onReceivePing(dat, contents):
    dat.sendPong(contents)

def onReceivePong(dat, contents):
    return

def onReceiveText(dat, rowIndex, message):
    try:
        data = json.loads(message)
        if data.get('type') == 'auth_required':
            token = str(parent().par.Accesstoken.eval()).strip()
            if token:
                dat.sendText(json.dumps({'type': 'auth', 'token': token}))
        elif data.get('type') == 'probe_ready':
            parent().store('probe_ready', True)
        elif (data.get('type') == 'pong' and isinstance(data.get('sent_at'), (int, float))
              and data['sent_at'] == parent().fetch('probe_sent_at', None)):
            parent().store('probe_waiting', False)
            parent().par.Ping = f"{(time.perf_counter() - data['sent_at']) * 1000:.1f} ms"
    except (ValueError, TypeError, AttributeError):
        pass
'''

EXEC_SEND_FRAME_CODE = UPLOAD_ID_CONSTANTS + '''import cv2
import numpy as np
import time
import random
import json

# me - this DAT
# frame - current timeline frame number

frame_count = 0
frame_id_seq = 0
last_audio_send_time = 0.0
last_audio_beat_time = 0.0
audio_armed = True

def onStart():
    return

def onCreate():
    return

def onExit():
    return

def handle_audio_reactivity(now):
    mode = getattr(parent().par, 'Mode', None)
    if mode is not None and mode.eval() in ('world', 'krea', 'ltx'):
        return
    global last_audio_send_time, last_audio_beat_time, audio_armed
    p = parent().par
    p_aud = getattr(p, 'Audiorx', None)
    if not p_aud or not p_aud.eval():
        audio_armed = True
        return

    # Check connected in_audio CHOP or designated Audio CHOP Source
    audio_op = op('in_audio')
    if not audio_op or audio_op.numChans == 0:
        p_src = getattr(p, 'Audiochop', None)
        if p_src and p_src.eval():
            audio_op = op(p_src.eval())

    if not audio_op or audio_op.numChans == 0:
        return

    try:
        # Read peak audio energy across channels
        vals = [abs(float(audio_op[i].eval())) for i in range(audio_op.numChans)]
        amp = max(vals) if vals else 0.0
        
        # 1. Beat Detection / Trigger Seed Randomize
        thresh = float(getattr(p, 'Audseedthresh', 0.8))
        rising = audio_armed and amp >= thresh
        if amp >= thresh:
            audio_armed = False
        elif amp < thresh * 0.75:
            audio_armed = True
        if rising and (now - last_audio_beat_time > 0.35):
            last_audio_beat_time = now
            p_seed = getattr(p, 'Seed', None)
            if p_seed is not None:
                p_seed.val = random.randint(1, 999999)
                print(f"[StreamDiffusion] Audio Beat Detected (amp={amp:.2f} >= {thresh:.2f}) -> Random Seed {p_seed.val}")

        # Text mode reacts through seeds; preparing an unused img2img denoise
        # schedule on every audio change would compete with text inference.
        mode = getattr(p, 'Mode', None)
        if mode is not None and mode.eval() != 'img2img':
            return

        # 2. Audio-driven Denoise Modulation (throttled to max 10 updates/sec)
        gain = float(getattr(p, 'Audstrength', 0.3))
        base_str = float(getattr(p, 'Strength', 0.6))
        eff_str = min(1.0, max(0.1, base_str + amp * gain))
        
        last_sent = parent().fetch('last_sent_audio_str', base_str)
        if abs(eff_str - last_sent) > 0.06 and (now - last_audio_send_time > 0.1):
            last_audio_send_time = now
            parent().store('last_sent_audio_str', eff_str)
            for name in ['websocket1_callbacks', 'websocket1_callbacks1']:
                cb = op(name)
                if cb and hasattr(cb.module, 'send_control'):
                    cb.module.send_control(force=True, strength_override=eff_str)
                    break
    except Exception as e:
        pass

def upload_due(now):
    last_send = parent().fetch('last_send_time', 0.0)
    elapsed = now - last_send
    period = parent().fetch('upload_min_period', 0.0)
    if not period or parent().fetch('rtc_session', None) or parent().fetch('rtc_video_active', False):
        return parent().fetch('can_send', True) or elapsed >= 0.25

    # Account for floating-point rounding at exact timeline boundaries.
    if last_send and elapsed + 1e-6 < period:
        return False
    pending = parent().fetch('upload_send_times', {})
    if not pending:
        return True

    window = parent().fetch('upload_window', 1)
    rtt = parent().fetch('upload_rtt', 0.0)
    processing = parent().fetch('upload_processing', 0.0)
    if not rtt or not processing or len(pending) >= window:
        # Warm up one input at a time until we know the model's speed.
        # Probe a stalled window without losing timestamps for late results.
        return elapsed >= max(1.0, 2 * rtt, 2 * period, 2 * processing)
    # A matched result can release a slot before the estimated deadline.
    # Keep spacing captures by at least one server processing interval.
    return elapsed + 1e-6 >= processing and (
        parent().fetch('can_send', False) or elapsed >= rtt / window)

def send_display_acks(display_ms, client_frame_ms):
    # Only cooked frames can grant credit. Keep failed messages separately so
    # the next timeline tick can retry without cooking the same image again.
    messages = parent().fetch('retry_frame_acks', [])
    if display_ms is not None:
        pending = parent().fetch('pending_frame_acks', [])
        if pending:
            cumulative = parent().fetch('cumulative_frame_ack', False)
            messages = [] if cumulative else list(messages)
            id_field = 'through_frame_id' if cumulative else 'frame_id'
            for frame_id in pending:
                ack = {'type': 'frame_ack', id_field: frame_id,
                       'display_ms': round(display_ms, 1), 'client_frame_ms': round(client_frame_ms, 1)}
                messages.append(json.dumps(ack, separators=(',', ':')))
            messages = messages[-6:]
            parent().store('pending_frame_acks', [])
    if not messages:
        return
    stream = op('websocket1')
    sent = 0
    if stream and stream.par.active.eval():
        for message in messages:
            try:
                result = stream.sendText(message)
            except Exception:
                break
            if isinstance(result, int) and result <= 0:
                break
            sent += 1
    parent().store('retry_frame_acks', messages[sent:])

def onFrameStart(frame):
    global frame_count, frame_id_seq
    now = time.perf_counter()
    rtc_callback = op('webrtc_callbacks')
    if rtc_callback and hasattr(rtc_callback, 'module'):
        rtc_callback.module.tick(now)
    previous_tick = parent().fetch('display_tick', now)
    client_frame_ms = max(0.0, (now - previous_tick) * 1000)
    parent().store('display_tick', now)

    display_par = getattr(parent().par, 'Displaymode', None)
    input_preview = display_par is not None and display_par.eval() == 'input'
    display_ms = None
    if input_preview or parent().fetch('display_pending', False):
        display_started = time.perf_counter()
        receiver = op('script_receiver')
        if receiver and not (parent().fetch('rtc_video_active', False)
                             and display_par is not None and display_par.eval() == 'ai'):
            receiver.cook(force=True)
        display_ms = (time.perf_counter() - display_started) * 1000
        parent().store('display_pending', False)
    send_display_acks(display_ms, client_frame_ms)

    if parent().fetch('client_options_pending', False):
        parent().store('client_options_pending', False)
        for name in ['websocket1_callbacks', 'websocket1_callbacks1']:
            callback = op(name)
            if callback:
                callback.module.send_client_options()
                break

    if parent().fetch('control_pending', False):
        parent().store('control_pending', False)
        for name in ['websocket1_callbacks', 'websocket1_callbacks1']:
            cb = op(name)
            if cb and hasattr(cb.module, 'send_control'):
                cb.module.send_control(force=True)
                break

    ws = op('websocket1')
    probe = op('latency_ws')
    if probe and parent().fetch('probe_ready', False):
        sent = parent().fetch('probe_sent_at', 0.0)
        waiting = parent().fetch('probe_waiting', False)
        if now - sent >= (10.0 if waiting else 2.0):
            if waiting:
                parent().par.Ping = 'Timeout (>10s)'
            parent().store('probe_sent_at', now)
            parent().store('probe_waiting', True)
            try:
                probe.sendText(json.dumps({'type': 'ping', 'sent_at': now}))
            except Exception:
                parent().store('probe_ready', False)
    if parent().fetch('connected', False) and now - parent().fetch('last_frame_receive', now) > 2.0:
        p_fps = getattr(parent().par, 'Fps', None)
        if p_fps is not None:
            p_fps.val = '0.0 FPS'
        p_status = getattr(parent().par, 'Status', None)
        if p_status is not None and parent().fetch('server_ready', False):
            phase = parent().fetch('world_phase', None)
            status = parent().fetch('world_status', '')
            p_status.val = status if phase and phase != 'streaming' and status else 'Connected (Waiting for video)'
    if (ws and ws.par.active.eval() and parent().fetch('handshake_complete', False)
            and now - parent().fetch('last_ping_time', 0.0) >= 2.0):
        parent().store('last_ping_time', now)
        try:
            ws.sendText(json.dumps({'type': 'ping', 'sent_at': now}))
        except Exception:
            pass
    
    # Process audio reactivity across both txt2img and img2img modes
    handle_audio_reactivity(now)
    
    # Only active when in img2img mode
    mode_par = getattr(parent().par, 'Mode', None)
    if not mode_par or mode_par.eval() != 'img2img':
        return
        
    if not ws or not ws.par.active.eval():
        return
    if not parent().fetch('connected', False) or not parent().fetch('server_ready', False):
        return

    if not upload_due(now):
        return

    # Fit on the GPU before downloading the texture, reducing readback by 4x
    # at the default 512 output resolution. Keep the full-size comparison input.
    cam = op('fit_send') or op('null_cam')
    if not cam:
        return
        
    try:
        cam.cook(force=True)
        arr = cam.numpyArray()
        if arr is not None:
            # Float32 texture (0.0..1.0) to uint8 (0..255)
            img_rgb = (np.clip(arr[:, :, :3], 0.0, 1.0) * 255).astype(np.uint8)
            img_bgr = cv2.cvtColor(np.ascontiguousarray(img_rgb[::-1]), cv2.COLOR_RGB2BGR)
            
            # Keep the chosen aspect ratio, with upload's longest edge <=256.
            height, width = img_bgr.shape[:2]
            scale = min(1.0, 256.0 / max(width, height))
            img_small = img_bgr if scale == 1.0 else cv2.resize(
                img_bgr, (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA)
            ret, buf = cv2.imencode('.jpg', img_small, [int(cv2.IMWRITE_JPEG_QUALITY), 55])
            if ret:
                data = buf.tobytes()
                frame_id_seq = (frame_id_seq + 1) % (1 << (8 * UPLOAD_ID_BYTES))
                tagged = parent().fetch('upload_id_echo', False) and not parent().fetch('rtc_video_active', False)
                if tagged:
                    data = UPLOAD_ID_PREFIX + frame_id_seq.to_bytes(UPLOAD_ID_BYTES, 'big') + data
                    sent_at = time.perf_counter()
                
                # Chunk into <= 4096 byte slices to strictly stay under OpenSSL TLS record limit (16KB)
                CHUNK_SIZE = 4096
                total_chunks = (len(data) + CHUNK_SIZE - 1) // CHUNK_SIZE
                
                for chunk_idx in range(total_chunks):
                    start = chunk_idx * CHUNK_SIZE
                    end = min(start + CHUNK_SIZE, len(data))
                    chunk = data[start:end]
                    # 7-byte chunk header: b"FRM:" (4B) + frame_id (1B) + chunk_idx (1B) + total_chunks (1B)
                    header = b'FRM:' + bytes([frame_id_seq % 256, chunk_idx, total_chunks])
                    result = ws.sendBinary(header + chunk)
                    if isinstance(result, int) and result <= 0:
                        return
                
                # A partial send has no result and must not consume a slot.
                if tagged:
                    upload_times = parent().fetch('upload_send_times', {})
                    upload_times[frame_id_seq] = sent_at
                    if len(upload_times) > 512:
                        del upload_times[next(iter(upload_times))]
                    parent().store('upload_send_times', upload_times)
                parent().store('can_send', False)
                parent().store('last_send_time', now)
                frame_count += 1
                if frame_count % 30 == 1:
                    print(f"[StreamDiffusion] Streaming input frame #{frame_count} ({len(data)} bytes in {total_chunks} chunk(s))")
    except Exception as e:
        print('[StreamDiffusion] Error in exec_send_frame:', e)

def onFrameEnd(frame):
    return

def onPlayStateChange(state):
    return

def onDeviceChange():
    return

def onProjectPreSave():
    return

def onProjectPostSave():
    return
'''

PAREXEC_CODE = '''import os
import json
import time
import datetime
import random
import cv2
import numpy as np
from urllib.parse import urlsplit, urlunsplit

# me - this DAT
# par - the parameter that changed
# prev - the previous value

def server_port():
    try:
        parsed = urlsplit(str(parent().par.Serverurl.eval()).strip())
        return parsed.port or (443 if parsed.scheme in ('https', 'wss') else 80)
    except ValueError:
        return 443

def server_address(probe=False):
    parsed = urlsplit(str(parent().par.Serverurl.eval()).strip())
    host = parsed.hostname or ''
    if not host:
        return ''
    if ':' in host:
        host = '[' + host + ']'
    path = parsed.path.rsplit('/ws/stream', 1)[0] + '/ws/ping' if probe else parsed.path
    # The native DAT requires the port only in its separate Port parameter.
    return urlunsplit((parsed.scheme, host, path, parsed.query, ''))

def probe_url():
    return server_address(probe=True)

def onValueChange(par, prev):
    try:
        if par.name == 'Serverlocation':
            previous = 'workstation' if str(prev) in ('workstation', '1') else 'colab'
            parent().store(previous + '_server_url', str(parent().par.Serverurl.eval()))
            parent().par.Connect = False
            location = str(par.eval())
            default = 'ws://127.0.0.1:8000/ws/stream' if location == 'workstation' else ''
            parent().par.Serverurl = parent().fetch(location + '_server_url', default)
            parent().par.Status = 'Server location changed; enable Connect when ready'
        elif par.name == 'Accesstoken':
            parent().par.Connect = False
            parent().par.Status = 'Access token changed; reconnect to authenticate'
        elif par.name == 'Serverurl':
            value = str(par.eval()).strip()
            if value:
                parsed = urlsplit(value)
                scheme = {'http': 'ws', 'https': 'wss'}.get(parsed.scheme, parsed.scheme)
                try:
                    port = parsed.port
                except ValueError:
                    port = 0
                if scheme not in ('ws', 'wss') or not parsed.hostname or port == 0 or parsed.username is not None:
                    parent().par.Connect = False
                    parent().par.Status = 'Paste a valid server WebSocket URL'
                    return
                path = '/ws/stream' if parsed.path in ('', '/') else parsed.path
                normalized = urlunsplit((scheme, parsed.netloc, path, parsed.query, ''))
                if normalized != value:
                    par.val = normalized
        elif par.name in ('Framewindow', 'Videoquality', 'Videotransport'):
            if par.name == 'Videotransport':
                cb = op('webrtc_callbacks')
                if cb:
                    cb.module.reset()
            parent().store('client_options_pending', True)
        elif par.name == 'Resolution' and parent().fetch('resolution_locked', False):
            width, height = parent().fetch('server_resolution', (512, 512))
            fixed = str(width) if width == height else f'{width}x{height}'
            if str(par.eval()) != fixed:
                par.val = fixed
                parent().par.Status = f'Backend fixed at {width} x {height}; select startup size in server launcher'
        elif par.name in ['Prompta', 'Promptb', 'Promptblend', 'Negprompt', 'Prompt', 'Mode', 'Source', 'Strength', 'Seed', 'Resolution']:
            # Coalesce simultaneous CHOP/slider changes into one control packet.
            parent().store('control_pending', True)
        elif par.name in ('Worldbuttons', 'Worldmousex', 'Worldmousey', 'Worldpaused',
                          'Worldseedsource', 'Worldautoseed', 'Worldseedinterval', 'Kreapaused', 'Ltxpaused',
                          'Ltxcontinuous', 'Ltxchain', 'Ltxrefresh'):
            parent().store('control_pending', True)
        elif par.name == 'Displaymode':
            rec = op('script_receiver')
            if rec:
                rec.cook(force=True)
        elif par.name == 'Connect':
            if par.eval() and not str(parent().par.Serverurl.eval()).strip():
                par.val = False
                parent().par.Status = 'Paste the server WebSocket URL first'
            elif not par.eval():
                p_status = getattr(parent().par, 'Status', None)
                if p_status is not None:
                    p_status.val = 'Disconnected'
    except Exception as e:
        print('[StreamDiffusion] parexec onValueChange error:', e)

def onPulse(par):
    try:
        if par.name == 'Ltxgenerate':
            if str(parent().par.Mode.eval()) == 'ltx':
                op('websocket1_callbacks').module.send_control(force=True, ltx_generate=True)
        elif par.name == 'Kreareset':
            if str(parent().par.Mode.eval()) == 'krea':
                op('websocket1_callbacks').module.send_control(force=True, krea_reset=True)
        elif par.name == 'Worldseed':
            send_world_seed()
        elif par.name == 'Worldpromptseed':
            if str(parent().par.Mode.eval()) == 'world':
                parent().par.Worldseedsource = 'sdturbo'
                cb = op('websocket1_callbacks')
                cb.module.send_control(world_reseed=True)
        elif par.name == 'Worldreset':
            if str(parent().par.Mode.eval()) == 'world':
                cb = op('websocket1_callbacks')
                cb.module.send_control(force=True, world_reset=True)
        elif par.name == 'Randomseed':
            p_seed = getattr(parent().par, 'Seed', None)
            if p_seed is not None:
                p_seed.val = random.randint(1, 999999)
        elif par.name in ['Sendprompt', 'Submitprompt']:
            for name in ['websocket1_callbacks', 'websocket1_callbacks1']:
                cb = op(name)
                if cb and hasattr(cb.module, 'send_control'):
                    cb.module.send_control(force=True)
                    break
        elif par.name == 'Snapshot':
            save_snapshot()
    except Exception as e:
        print('[StreamDiffusion] parexec onPulse error:', e)

def send_world_seed():
    if (parent().fetch('server_backend', '') != 'waypoint'
            or not parent().fetch('server_ready', False)):
        parent().par.Status = 'Connect a Waypoint server before seeding a world'
        return
    cam, ws = op('null_cam'), op('websocket1')
    if not cam or not ws or not ws.par.active.eval():
        return
    source_par = getattr(parent().par, 'Worldseedsource', None)
    if source_par is not None and source_par.eval() != 'input':
        source_par.val = 'input'
        op('websocket1_callbacks').module.send_control()
    cam.cook(force=True)
    arr = cam.numpyArray()
    if arr is None:
        parent().par.Status = 'Choose an Input Source containing a scene image'
        return
    rgb = (np.clip(arr[::-1, :, :3], 0, 1) * 255).astype(np.uint8)
    bgr = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)
    # Bound capture and transmission while preserving the native source ratio.
    height, width = bgr.shape[:2]
    scale = min(1.0, 1280.0 / max(width, height))
    if scale < 1:
        bgr = cv2.resize(bgr, (round(width * scale), round(height * scale)))
    for quality in (90, 75, 55, 35):
        ok, buf = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok and len(buf) <= 512 * 1024:
            break
    else:
        parent().par.Status = 'Seed image could not fit the upload limit'
        return
    data = buf.tobytes()
    frame_id = (parent().fetch('world_seed_id', 0) + 1) % 256
    parent().store('world_seed_id', frame_id)
    count = (len(data) + 4095) // 4096
    ws.sendText(json.dumps({'type': 'world_seed'}))
    for index in range(count):
        ws.sendBinary(b'FRM:' + bytes([frame_id, index, count]) + data[index*4096:(index+1)*4096])
    parent().par.Status = 'World seed sent; first generation may compile for several minutes'
    parent().store('world_phase', 'seeding')
    parent().store('world_status', 'World seed sent; waiting for server confirmation')


def save_snapshot():
    try:
        data = parent().fetch('last_frame_bytes', None)
        if not data:
            print('[StreamDiffusion] Cannot take snapshot: No AI frame received yet.')
            return
            
        nparr = np.frombuffer(data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            print('[StreamDiffusion] Cannot take snapshot: Failed to decode frame.')
            return
            
        snap_dir_par = getattr(parent().par, 'Snapdir', None)
        dir_name = snap_dir_par.eval() if snap_dir_par else 'captures'
        if not os.path.isabs(dir_name):
            dir_name = os.path.join(project.folder, dir_name)
        os.makedirs(dir_name, exist_ok=True)
        
        ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        base_fn = f"sd_capture_{ts}"
        img_path = os.path.join(dir_name, f"{base_fn}.png")
        meta_path = os.path.join(dir_name, f"{base_fn}.json")
        
        if not cv2.imwrite(img_path, img):
            raise OSError('Could not write snapshot PNG: ' + img_path)
        
        p = parent().par
        meta = {
            'timestamp': datetime.datetime.now().isoformat(),
            'prompt_a': str(getattr(p, 'Prompta', getattr(p, 'Prompt', ''))),
            'prompt_b': str(getattr(p, 'Promptb', '')),
            'prompt_blend': float(getattr(p, 'Promptblend', 0.0)),
            'neg_prompt': str(getattr(p, 'Negprompt', '')),
            'strength': float(getattr(p, 'Strength', 0.6)),
            'seed': int(getattr(p, 'Seed', 42)),
            'mode': str(getattr(p, 'Mode', 'txt2img')),
            'backend': parent().fetch('server_backend', 'sd-turbo'),
            'world_buttons': str(getattr(p, 'Worldbuttons', '')),
            'world_camera_per_step': [float(getattr(p, 'Worldmousex', 0)), float(getattr(p, 'Worldmousey', 0))],
            'engine': str(getattr(p, 'Engine', '')),
            'fps': str(getattr(p, 'Fps', '')),
            'inference_time': str(getattr(p, 'Gputime', '')),
            'output_resolution': f"{img.shape[1]}x{img.shape[0]}",
            'output_width': img.shape[1],
            'output_height': img.shape[0],
            'server_processing': str(getattr(p, 'Servertime', '')),
            'frame_round_trip': str(getattr(p, 'Frametime', '')),
            'network_ping': str(getattr(p, 'Ping', '')),
            'video_quality': str(getattr(p, 'Videoquality', 'balanced')),
            'video_frame_size': str(getattr(p, 'Framesize', '')),
            'video_delivery_rtt': str(getattr(p, 'Deliverytime', '')),
            'display_cook_time': str(getattr(p, 'Cooktime', '')),
            'vram': str(getattr(p, 'Vram', '')),
            'gpu_temp': str(getattr(p, 'Gputemp', '')),
            'model': str(getattr(p, 'Modelname', ''))
        }
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(meta, f, indent=2)
            
        print(f"[StreamDiffusion] Snapshot saved successfully to:\\n  {img_path}\\n  {meta_path}")
        p_status = getattr(parent().par, 'Status', None)
        if p_status is not None:
            p_status.val = f"Saved: {base_fn}.png"
    except Exception as e:
        print('[StreamDiffusion] Error saving snapshot:', e)
'''

CPARM_CONTENT = f'''?
pages 5 StreamDiffusion Streaming World Krea LTX
772804879 Videotransport "Video Transport" 1 1 0 0 1 1 1 2 0 "" "" Streaming 4097 2 webrtc "WebRTC (automatic fallback)" websocket "WebSocket images (JPEG / WebP)" 0
772804868 Transportstate "Active Video Transport" 1 1 0 0 1 1 1 2 0 "" "" Streaming 1
772804879 Serverlocation "Server Location" 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 4097 2 colab "Google Colab" workstation "RTX Workstation (Windows / Linux)" 0
772804868 Serverurl "Server WebSocket URL" 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 1
772804868 Accesstoken "Workstation Access Token" 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 2
772804867 Connect "Connect to Server" 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 3
772804879 Mode "Generation Mode" 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 4097 5 txt2img "Text-to-Video" img2img "Image / Noise to Image" world "World Model (Waypoint)" krea "Krea Realtime (Text-to-Video)" ltx "LTX-2.5 (Clip Generation)" 4
{resolution_parameter()}
772804879 Source "Input Source" 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 4097 3 in1 "External Input (in1)" cam "Webcam (cam_in)" noise "Internal Noise" 6
772804879 Displaymode "Display Mode" 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 4097 4 ai "AI Output Only" sidebyside "Side-by-Side (Input | Output)" wipe "Split Wipe (50/50)" input "Input Only" 7
772804868 Prompta "Prompt A" 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 8
772804868 Promptb "Prompt B" 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 9
772804865 Promptblend "Prompt Blend (A <-> B)" 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 10
772804868 Negprompt "Negative Prompt" 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 11
772804869 Submitprompt "Submit Prompts" 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 12
772804865 Strength "Denoise Strength" 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 13
772804866 Seed Seed 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 14
772804869 Randomseed "Randomize Seed" 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 15
772804869 Snapshot "Take Snapshot (PNG+JSON)" 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 16
772804868 Snapdir "Snapshot Directory" 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 17
772804867 Audiorx "Audio Reactivity" 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 18
772804868 Audiochop "Audio CHOP Source" 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 19
772804865 Audstrength "Audio -> Denoise Gain" 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 20
772804865 Audseedthresh "Audio Beat Seed Threshold" 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 21
772804868 Status Status 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 22
772804868 Engine "Acceleration Engine" 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 23
772804868 Fps "Effective FPS" 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 24
772804868 Gputime "GPU Inference" 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 25
772804868 Ping "Network Probe RTT" 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 26
772804868 Vram "GPU VRAM" 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 27
772804868 Gputemp "GPU Temp" 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 28
772804868 Servertime "Server Frame Processing" 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 29
772804868 Frametime "Frame Round Trip" 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 30
772804868 Streamrtt "Stream Control RTT" 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 31
772804879 Framewindow "Video Buffer (frames)" 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 4097 4 1 "1 (lowest latency)" 2 "2" 3 "3 (balanced)" 6 "6 (higher throughput)" 32
772804879 Videoquality "Video Quality" 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 4097 4 compact "Compact WebP (12 KB target)" fast "Fast (48 KB target)" balanced "Balanced (64 KB target)" detail "Detail (larger frames)" 33
772804868 Framesize "Video Frame Size" 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 34
772804868 Deliverytime "Video Delivery RTT" 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 35
772804868 Cooktime "Display Cook" 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 36
772804868 Streamwait "Video Buffer Wait" 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 37
772804868 Modelname "Server Model" 1 1 0 0 1 1 1 2 0 "" "" StreamDiffusion 38
772804869 Worldseed "Seed World from Input" 1 1 0 0 1 1 1 2 0 "" "" World 0
772804869 Worldreset "Reset World (reuse seed)" 1 1 0 0 1 1 1 2 0 "" "" World 1
772804867 Worldpaused "Pause World" 1 1 0 0 1 1 1 2 0 "" "" World 2
772804868 Worldbuttons "World Button Codes (comma separated)" 1 1 0 0 1 1 1 2 0 "" "" World 3
772804865 Worldmousex "Camera X per Step (-1 to 1)" 1 1 0 0 1 1 1 2 0 "" "" World 4
772804865 Worldmousey "Camera Y per Step (-1 to 1)" 1 1 0 0 1 1 1 2 0 "" "" World 5
772804879 Worldseedsource "World Seed Source" 1 1 0 0 1 1 1 2 0 "" "" World 4097 2 input "Input Image" sdturbo "Prompt Model (A/B)" 6
772804867 Worldautoseed "Auto Reseed (scene cuts)" 1 1 0 0 1 1 1 2 0 "" "" World 7
772804865 Worldseedinterval "Reseed Interval (seconds, 1-3600)" 1 1 0 0 1 1 1 2 0 "" "" World 8
772804869 Worldpromptseed "Generate Seed from Prompt" 1 1 0 0 1 1 1 2 0 "" "" World 9
772804868 Worldseedinfo "Prompt Seed Status" 1 1 0 0 1 1 1 2 0 "" "" World 10
772804867 Kreapaused "Pause Krea" 1 1 0 0 1 1 1 2 0 "" "" Krea 0
772804869 Kreareset "Reset Krea Clip" 1 1 0 0 1 1 1 2 0 "" "" Krea 1
772804868 Kreainfo "Krea Clip Progress" 1 1 0 0 1 1 1 2 0 "" "" Krea 2
772804867 Ltxcontinuous "Continuous Generation" 1 1 0 0 1 1 1 2 0 "" "" LTX 0
772804869 Ltxgenerate "Generate or Restart" 1 1 0 0 1 1 1 2 0 "" "" LTX 1
772804867 Ltxpaused "Pause LTX" 1 1 0 0 1 1 1 2 0 "" "" LTX 2
772804867 Ltxchain "Continue Scene from Last Frame" 1 1 0 0 1 1 1 2 0 "" "" LTX 3
772804868 Ltxspeed "LTX Generation Speed" 1 1 0 0 1 1 1 2 0 "" "" LTX 4
772804868 Ltxinfo "LTX Clip Progress" 1 1 0 0 1 1 1 2 0 "" "" LTX 5
772804868 Ltxplayback "Steady Playback" 1 1 0 0 1 1 1 2 0 "" "" LTX 6
772804866 Ltxrefresh "Scene Refresh (0=Off)" 1 1 0 0 1 1 1 2 0 "" "" LTX 7
?
'''

PARM_CONTENT = '''?
pageindex 0 5
Videotransport 67108928 webrtc
Transportstate 67109184 "Disconnected"
Serverlocation 67108928 colab
Serverurl 67108928 ""
Accesstoken 67108928 ""
Connect 67108928 off
Mode 67108928 txt2img
Resolution 67108928 512
Source 67108928 in1
Displaymode 67108928 ai
Prompta 67108928 "cinematic cyberpunk cityscape, neon lights, 8k, detailed"
Promptb 67108928 "bioluminescent alien jungle, glowing flora, ethereal, 8k"
Promptblend 67108928 0.0
Negprompt 67108928 "blurry, low quality, distorted, watermark"
Strength 67108928 0.6
Seed 67108928 42
Snapdir 67108928 captures
Audiorx 67108928 off
Audiochop 67108928 in_audio
Audstrength 67108928 0.3
Audseedthresh 67108928 0.8
Status 67109184 Disconnected
Engine 67109184 "--"
Fps 67109184 "0.0 FPS"
Gputime 67109184 "-- ms"
Ping 67109184 "-- ms"
Vram 67109184 "--"
Gputemp 67109184 "--"
Servertime 67109184 "-- ms"
Frametime 67109184 "-- ms"
Streamrtt 67109184 "-- ms"
Framewindow 67108928 3
Videoquality 67108928 balanced
Framesize 67109184 "-- KB"
Deliverytime 67109184 "-- ms"
Cooktime 67109184 "-- ms"
Streamwait 67109184 "-- ms"
Modelname 67109184 "--"
Worldpaused 67108928 off
Worldbuttons 67108928 ""
Worldmousex 67108928 0
Worldmousey 67108928 0
Worldseedsource 67108928 input
Worldautoseed 67108928 on
Worldseedinterval 67108928 5
Worldseedinfo 67109184 "Prompt model: --"
Kreapaused 67108928 off
Kreainfo 67109184 "Waiting for Krea"
Ltxpaused 67108928 off
Ltxcontinuous 67108928 on
Ltxchain 67108928 on
Ltxspeed 67109184 "0.00 new FPS"
Ltxinfo 67109184 "Waiting for LTX"
Ltxplayback 67109184 "Waiting for lookahead"
Ltxrefresh 67108928 4
?
'''

IN_AUDIO_N = '''CHOP:in
tile -550 -350 130 90
flags =  parlanguage 0
color 0.67 0.67 0.67 
end
'''

IN_AUDIO_PARM = '''?
label 201326609 "" me.name
?
'''

def make_td_text(code_str: str) -> bytes:
    code_bytes = code_str.encode('utf-8')
    header = (
        b'2\n'
        + struct.pack('<5I', 42, 1, 1, 1, 1)
        + b'\x02'
        + struct.pack('>I', len(code_bytes))
    )
    return header + code_bytes

def write_text_file(path: str, code_str: str):
    data = make_td_text(code_str)
    with open(path, 'wb') as f:
        f.write(data)
    print(f"Wrote {path} (total: {len(data)} bytes, code: {len(code_str.encode('utf-8'))} bytes)")

def find_collapse_executable(location=None):
    location = location or os.environ.get('TOUCHDESIGNER_BIN')
    candidates = []
    if location:
        path = Path(location).expanduser()
        candidates.append(path / 'toecollapse.exe' if path.is_dir() else path)
    else:
        executable = shutil.which('toecollapse')
        if executable:
            candidates.append(Path(executable))
        install_root = Path(os.environ.get('ProgramFiles', 'C:/Program Files')) / 'Derivative'
        candidates.append(install_root / 'TouchDesigner/bin/toecollapse.exe')
        if install_root.exists():
            candidates.extend(sorted(install_root.glob('TouchDesigner.*/bin/toecollapse.exe'), reverse=True))
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError('Cannot find toecollapse. Set TOUCHDESIGNER_BIN or pass --td-bin with your TouchDesigner bin folder.')


def publish_file(source, destination):
    # Copy to the destination volume before replacement, so a failed native
    # build or interrupted copy leaves the previous working artifact intact.
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=destination.name + '.', suffix='.tmp', delete=False) as handle:
        temporary = Path(handle.name)
    try:
        shutil.copy2(source, temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def build_toe_and_tox(project_dir=None, collapse_exe=None):
    root = Path(project_dir or Path(__file__).resolve().parent).resolve()
    compiler = find_collapse_executable(collapse_exe)
    source = root / 'colab-sd.toe.dir'
    project = source / 'project1'
    component = project / 'StreamDiffusion_Remote'
    toc = root / 'colab-sd.toe.toc'
    for required in (component, toc, source / '.build'):
        if not required.exists():
            raise FileNotFoundError(f'Missing build source: {required}')
    callbacks = {
        'script_receiver_callbacks.text': SCRIPT_RECEIVER_CODE,
        'script_receiver_callbacks1.text': SCRIPT_RECEIVER_CODE,
        'websocket1_callbacks.text': WEBSOCKET_CODE,
        'websocket1_callbacks1.text': WEBSOCKET_CODE,
        'parexec_controls.text': PAREXEC_CODE,
        'exec_send_frame.text': EXEC_SEND_FRAME_CODE,
        'latency_callbacks.text': LATENCY_CODE,
        'webrtc_callbacks.text': WEBRTC_CODE,
    }
    for name, code in callbacks.items():
        compile(code, name, 'exec')

    (project / 'StreamDiffusion_Remote.cparm').write_text(CPARM_CONTENT, encoding='utf-8', newline='\n')
    (project / 'StreamDiffusion_Remote.parm').write_text(PARM_CONTENT, encoding='utf-8', newline='\n')
    (component / 'in_audio.n').write_text(IN_AUDIO_N, encoding='utf-8', newline='\n')
    (component / 'in_audio.parm').write_text(IN_AUDIO_PARM, encoding='utf-8', newline='\n')
    (component / 'websocket1.parm').write_text(
        '?\nactive 17 on parent().par.Connect\nnetaddress 17 "" op("parexec_controls").module.server_address()\n'
        'port 17 443 op("parexec_controls").module.server_port()\n'
        'callbacks 0 websocket1_callbacks\nclamp 0 on\nmaxlines 0 2\nlanguage 0 text\n?\n', encoding='utf-8', newline='\n')
    (component / 'latency_ws.n').write_text(
        'DAT:websocket\ntile -350 300 130 90\nflags = parlanguage 0\nend\n', encoding='utf-8', newline='\n')
    (component / 'latency_ws.parm').write_text(
        '?\nactive 0 off\nnetaddress 17 "" op("parexec_controls").module.probe_url()\n'
        'port 17 443 op("parexec_controls").module.server_port()\n'
        'callbacks 0 latency_callbacks\nclamp 0 on\nmaxlines 0 2\nlanguage 0 text\n?\n', encoding='utf-8', newline='\n')
    (component / 'latency_callbacks.n').write_text(
        'DAT:text\ntile 0 300 130 90\nflags = parlanguage 0\ndock latency_ws\nend\n', encoding='utf-8', newline='\n')
    (component / 'latency_callbacks.parm').write_text('?\nlanguage 0 python\n?\n', encoding='utf-8', newline='\n')
    controls = 'Serverlocation Serverurl Accesstoken Connect Mode Resolution Framewindow Videoquality Videotransport Source Displaymode Prompta Promptb Promptblend Negprompt Submitprompt Strength Seed Randomseed Snapshot Snapdir Audiorx Audiochop Audstrength Audseedthresh Worldseed Worldreset Worldpaused Worldbuttons Worldmousex Worldmousey Worldseedsource Worldautoseed Worldseedinterval Worldpromptseed Kreapaused Kreareset Ltxgenerate Ltxpaused Ltxcontinuous Ltxchain Ltxrefresh'
    (component / 'parexec_controls.parm').write_text(
        '?\nfromop 201326609 "" parent()\nop 67108864 ..\n'
        f'pars 67108864 "{controls}"\nlanguage 67108864 python\n?\n', encoding='utf-8', newline='\n')
    (component / 'fit512.parm').write_text(
        '?\nfit 0 fitoutside\noutputresolution 0 custom\n'
        'resolutionw 17 512 int(str(parent().par.Resolution.eval()).split("x")[0])\n'
        'resolutionh 17 512 int(str(parent().par.Resolution.eval()).split("x")[-1])\n'
        'outputaspect 0 resolution\n?\n', encoding='utf-8', newline='\n')
    (component / 'fit_send.n').write_text(
        'TOP:fit\ntile 50 -400 130 90\nflags =  parlanguage 0\ninputs\n{\n0 \tnull_cam\n}\ncolor 0.67 0.67 0.67\nend\n', encoding='utf-8', newline='\n')
    (component / 'fit_send.parm').write_text(
        '?\nfit 0 fitoutside\noutputresolution 0 custom\n'
        'resolutionw 17 256 max(1,round(op("null_cam").width*256/max(op("null_cam").width,op("null_cam").height)))\n'
        'resolutionh 17 256 max(1,round(op("null_cam").height*256/max(op("null_cam").width,op("null_cam").height)))\n'
        'outputaspect 0 resolution\n?\n', encoding='utf-8', newline='\n')
    native_nodes = {
        'webrtc1.n': 'DAT:webrtc\ntile -350 450 130 90\nflags = parlanguage 0\nend\n',
        'webrtc1.parm': '?\nactive 0 off\ncallbacks 0 webrtc_callbacks\n?\n',
        'webrtc_callbacks.n': 'DAT:text\ntile 0 450 130 90\nflags = parlanguage 0\ndock webrtc1\nend\n',
        'webrtc_callbacks.parm': '?\nlanguage 0 python\n?\n',
        'webrtc_video.n': 'TOP:videostreamin\ntile 0 600 130 90\nflags = parlanguage 0\nend\n',
        'webrtc_video.parm': '?\nactive 0 off\nmode 0 webrtc\nwebrtc 0 webrtc1\ndisablebuffering 0 on\nvideobufferframes 0 1\n?\n',
        'transport_output.n': 'TOP:switch\ntile 180 150 130 90\nflags = parlanguage 0\ninputs\n{\n0 script_receiver\n1 webrtc_video\n}\nend\n',
        'transport_output.parm': '?\nindex 17 0 int(parent().fetch("rtc_video_active",False))*int(parent().par.Displaymode.eval()=="ai")\n?\n',
        'null_output.n': 'TOP:null\ntile 250 150 130 90\nflags = parlanguage 0\ninputs\n{\n0 transport_output\n}\nend\n',
    }
    for name, content in native_nodes.items():
        (component / name).write_text(content, encoding='utf-8', newline='\n')
    for name, code in callbacks.items():
        write_text_file(component / name, code)
    entries = [line.strip() for line in toc.read_text(encoding='utf-8').splitlines() if line.strip()]
    for name in ('in_audio.n', 'in_audio.parm', 'fit_send.n', 'fit_send.parm',
                 'latency_ws.n', 'latency_ws.parm', 'latency_callbacks.n', 'latency_callbacks.parm', 'latency_callbacks.text',
                 *native_nodes, 'webrtc_callbacks.text'):
        entry = 'project1/StreamDiffusion_Remote/' + name
        if entry not in entries:
            entries.append(entry)
    toc.write_text('\n'.join(entries) + '\n', encoding='utf-8', newline='\n')

    # Build both archives away from working outputs. No existing project or
    # reusable component is replaced unless both native builds succeed.
    with tempfile.TemporaryDirectory(prefix='colab-sd-build-') as staging_name:
        staging = Path(staging_name).resolve()
        assert staging.is_relative_to(Path(tempfile.gettempdir()).resolve())
        shutil.copytree(source, staging / source.name)
        shutil.copy2(toc, staging / toc.name)
        tox_source = staging / 'StreamDiffusion_Remote.tox.dir'
        shutil.copytree(component, tox_source)
        for extension in ('n', 'parm', 'cparm'):
            shutil.copy2(project / f'StreamDiffusion_Remote.{extension}', tox_source / f'.{extension}')
        # A reusable component must not reference a TOP in the source project's
        # parent network. Its in1 connector remains available for new wiring.
        root_node = tox_source / '.n'
        root_node.write_text(re.sub(r'(?ms)^inputs\s*\n\{.*?^\}\n', '', root_node.read_text(encoding='utf-8')),
                             encoding='utf-8', newline='\n')
        shutil.copy2(source / '.build', tox_source / '.build')
        tox_entries = ['# 4 0 0 0 1'] + sorted(path.name for path in tox_source.iterdir() if path.is_file())
        (staging / 'StreamDiffusion_Remote.tox.toc').write_text('\n'.join(tox_entries) + '\n', encoding='utf-8', newline='\n')
        names = ('colab-sd.toe', 'StreamDiffusion_Remote.tox')
        for name in names:
            result = subprocess.run([str(compiler), name], cwd=staging, capture_output=True, text=True)
            artifact = staging / name
            if result.returncode != 0 or not artifact.is_file() or artifact.stat().st_size < 128:
                raise RuntimeError(f'Build failed for {name}: {result.stderr or result.stdout or "no valid archive produced"}')
        for name in names:
            publish_file(staging / name, root / name)
            print(f'Built {name}: {(root / name).stat().st_size} bytes')
    return tuple(root / name for name in names)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Build the TouchDesigner project and standalone component.')
    parser.add_argument('--td-bin', help='TouchDesigner bin folder or toecollapse executable')
    arguments = parser.parse_args()
    build_toe_and_tox(collapse_exe=arguments.td_bin)
