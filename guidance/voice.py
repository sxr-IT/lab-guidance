"""Windows 本地异步语音提醒，只朗读已审核的短提示。"""
import time


class Voice:
    def __init__(self):
        from win32com.client import Dispatch
        self.engine = Dispatch("SAPI.SpVoice")
        voices = self.engine.GetVoices("Language=804")
        if not voices.Count:
            raise RuntimeError("系统缺少简体中文语音")
        self.engine.Voice = voices.Item(0)
        self.last = {}

    def say(self, message):
        now = time.monotonic()
        if not message or now - self.last.get(message, -100) < 15:
            return False
        if not self.engine.WaitUntilDone(0):
            return False
        self.engine.Speak(message, 1)
        self.last[message] = now
        return True
