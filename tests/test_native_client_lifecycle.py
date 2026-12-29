import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import build_clean_toe as builder
from bridge_protocol import acknowledge_frame
from test_streaming import Par


class NativeLifecycleChecks(unittest.TestCase):
    def make_client(self):
        storage = {}
        pars = SimpleNamespace(Mode=Par('txt2img'), Resolution=Par('512'), Status=Par(''),
                               Framewindow=Par('3'), Videoquality=Par('balanced'), Engine=Par(''))
        component = SimpleNamespace(par=pars, fetch=lambda key, default=None: storage.get(key, default),
                                    store=lambda key, value: storage.__setitem__(key, value))
        ws = SimpleNamespace(par=SimpleNamespace(active=Par(True)), sendText=Mock())
        namespace = {'parent': lambda: component, 'op': lambda name: ws if name == 'websocket1' else None}
        exec(builder.WEBSOCKET_CODE, namespace)
        return storage, component, ws, namespace

    def welcome(self, namespace, ws, **capabilities):
        namespace['onReceiveText'](ws, 0, json.dumps({'type': 'welcome', 'protocol': 1, 'ready': True,
                                                    'width': 1024, 'height': 768, 'mode': 'txt2img',
                                                    'frame_ack': True, 'resolution_locked': True, **capabilities}))
        namespace['onReceiveText'](ws, 0, json.dumps({'type': 'configured', 'ready': True,
                                                    'width': 1024, 'height': 768, 'mode': 'txt2img'}))

    def display_client(self, **capabilities):
        storage, component, ws, callbacks = self.make_client()
        self.welcome(callbacks, ws, **capabilities)
        storage['last_ping_time'] = callbacks['time'].perf_counter()
        ws.sendText.reset_mock()
        receiver = SimpleNamespace(cook=Mock())
        runner = {'parent': lambda: component, 'op': {'websocket1': ws, 'script_receiver': receiver}.get}
        exec(builder.EXEC_SEND_FRAME_CODE, runner)
        return storage, ws, callbacks, runner['onFrameStart'], receiver

    def test_six_frame_burst_cooks_once_and_sends_one_ack_after_wrap(self):
        storage, ws, callbacks, tick, receiver = self.display_client(cumulative_frame_ack=True)
        for frame_id in (251, 252, 253, 254, 255, 0):
            callbacks['onReceiveBinary'](ws, bytes([frame_id, 0, 1]) + b'jpeg')
        callbacks['onConnect'](ws)
        ws.sendText.assert_not_called()
        self.assertEqual(storage['pending_frame_acks'], [0])
        tick(1)
        receiver.cook.assert_called_once_with(force=True)
        ws.sendText.assert_called_once()
        ack = json.loads(ws.sendText.call_args.args[0])
        self.assertEqual((ack['type'], ack['through_frame_id']), ('frame_ack', 0))
        self.assertNotIn('frame_id', ack)
        self.assertFalse(storage['retry_frame_acks'])

    def test_failed_display_ack_retries_without_another_frame_or_cook(self):
        storage, ws, callbacks, tick, receiver = self.display_client(cumulative_frame_ack=True)
        ws.sendText.side_effect = [OSError('socket busy'), -1, 90]
        callbacks['onReceiveBinary'](ws, bytes([7, 0, 1]) + b'jpeg')
        for frame in range(4):
            tick(frame)
        receiver.cook.assert_called_once()
        self.assertEqual(ws.sendText.call_count, 3)
        self.assertEqual(len({call.args[0] for call in ws.sendText.call_args_list}), 1)
        self.assertEqual(storage['retry_frame_acks'], [])

    def test_partial_frame_keeps_its_slot_until_complete_and_displayed(self):
        storage, ws, callbacks, tick, receiver = self.display_client(cumulative_frame_ack=True)
        outstanding = {254: 1.0, 255: 2.0, 0: 3.0}
        receive = callbacks['onReceiveBinary']
        receive(ws, bytes([254, 0, 1]) + b'first')
        receive(ws, bytes([255, 0, 1]) + b'second')
        receive(ws, bytes([0, 0, 2]) + b'thi')
        tick(1)
        self.assertEqual(storage['last_frame_bytes'], b'second')
        self.assertEqual(acknowledge_frame(outstanding, json.loads(ws.sendText.call_args.args[0])), 2.0)
        self.assertEqual(outstanding, {0: 3.0})
        receive(ws, bytes([0, 1, 2]) + b'rd')
        ws.sendText.assert_called_once()
        tick(2)
        self.assertEqual(storage['last_frame_bytes'], b'third')
        self.assertEqual(acknowledge_frame(outstanding, json.loads(ws.sendText.call_args.args[0])), 3.0)
        self.assertFalse(outstanding)
        self.assertEqual(receiver.cook.call_count, 2)

    def test_newer_display_supersedes_failed_ack_and_disconnect_discards_retries(self):
        storage, ws, callbacks, tick, _ = self.display_client(cumulative_frame_ack=True)
        ws.sendText.return_value = -1
        for frame_id in (1, 2):
            callbacks['onReceiveBinary'](ws, bytes([frame_id, 0, 1]) + b'jpeg')
            tick(frame_id)
            self.assertEqual(len(storage['retry_frame_acks']), 1)
            self.assertEqual(json.loads(storage['retry_frame_acks'][0])['through_frame_id'], frame_id)
        callbacks['onDisconnect'](ws)
        self.assertFalse(storage['cumulative_frame_ack'])
        self.assertFalse(storage['retry_frame_acks'])
        tick(3)
        self.assertEqual(ws.sendText.call_count, 2)

    def test_legacy_server_gets_individual_acks_and_only_unsent_messages_retry(self):
        storage, ws, callbacks, tick, receiver = self.display_client()
        ws.sendText.side_effect = [80, -1, 80, 80]
        for frame_id in (4, 5, 6):
            callbacks['onReceiveBinary'](ws, bytes([frame_id, 0, 1]) + b'jpeg')
        tick(1)
        self.assertEqual(len(storage['retry_frame_acks']), 2)
        tick(2)
        acks = [json.loads(call.args[0]) for call in ws.sendText.call_args_list]
        self.assertEqual([ack['frame_id'] for ack in acks], [4, 5, 5, 6])
        self.assertTrue(all('through_frame_id' not in ack for ack in acks))
        receiver.cook.assert_called_once()

    def test_native_welcome_before_connect_preserves_handshake_and_pending_acknowledgements(self):
        storage, component, ws, namespace = self.make_client()
        self.welcome(namespace, ws)
        namespace['onReceiveBinary'](ws, bytes([9, 0, 1]) + b'jpeg')
        namespace['onConnect'](ws)
        for key in ('connected', 'server_ready', 'handshake_complete', 'frame_ack_supported', 'display_pending'):
            self.assertTrue(storage[key], key)
        self.assertEqual(storage['pending_frame_acks'], [9])
        self.assertEqual(component.par.Resolution.val, '1024x768')

    def test_connect_before_welcome_and_disconnect_reset_remain_supported(self):
        storage, component, ws, namespace = self.make_client()
        namespace['onConnect'](ws)
        self.assertFalse(storage['handshake_complete'])
        self.welcome(namespace, ws)
        self.assertTrue(storage['handshake_complete'])
        namespace['onDisconnect'](ws)
        for key in ('connected', 'server_ready', 'handshake_complete', 'frame_ack_supported', 'display_pending'):
            self.assertFalse(storage[key], key)
        self.assertEqual(storage['pending_frame_acks'], [])

    def test_probe_ready_before_connect_is_not_overwritten(self):
        storage, component, ws, _ = self.make_client()
        component.par.Ping = '-- ms'
        namespace = {'parent': lambda: component}
        exec(builder.LATENCY_CODE, namespace)
        namespace['onReceiveText'](ws, 0, '{"type":"probe_ready"}')
        storage['probe_waiting'] = True
        namespace['onConnect'](ws)
        self.assertTrue(storage['probe_ready'])
        self.assertTrue(storage['probe_waiting'])
        namespace['onDisconnect'](ws)
        self.assertFalse(storage['probe_ready'])
        self.assertFalse(storage['probe_waiting'])

    def test_native_dat_address_separates_port_and_preserves_path_and_query(self):
        _, component, _, _ = self.make_client()
        namespace = {'parent': lambda: component}
        exec(builder.PAREXEC_CODE, namespace)
        cases = [('ws://127.0.0.1:8765/ws/stream', 'ws://127.0.0.1/ws/stream', 8765),
                 ('wss://host.example:8443/prefix/ws/stream?key=one',
                  'wss://host.example/prefix/ws/stream?key=one', 8443),
                 ('ws://[::1]:8765/ws/stream', 'ws://[::1]/ws/stream', 8765)]
        for value, address, port in cases:
            component.par.Serverurl = Par(value)
            self.assertEqual(namespace['server_address'](), address)
            self.assertEqual(namespace['server_port'](), port)
            self.assertEqual(namespace['probe_url'](), address.replace('/ws/stream', '/ws/ping'))

    def test_native_sockets_answer_protocol_keepalive_pings(self):
        for code in (builder.WEBSOCKET_CODE, builder.LATENCY_CODE):
            namespace = {}
            exec(code, namespace)
            dat = SimpleNamespace(sendPong=Mock())
            namespace['onReceivePing'](dat, b'keepalive')
            dat.sendPong.assert_called_once_with(b'keepalive')
