"""训练专用WSL向量适配器：Windows CUDA学习器 + Linux Python3.8游戏端。"""
import json
from pathlib import Path
import pickle
import queue
import subprocess
import threading
import time


class WSLVecEnv:
    def __init__(self, num_envs, spec, run_dir, distribution='Ubuntu'):
        self.num_envs = num_envs
        self.ready = queue.Queue()
        self.processes, self.logs, self.backlog = [], [], {}
        root = Path(__file__).resolve().parents[1]
        drive = root.drive[0].lower()
        linux_root = '/mnt/' + drive + root.as_posix()[2:]
        for i in range(num_envs):
            log = open(Path(run_dir) / f'wsl_worker_{i}.log', 'ab')
            cmd = ['wsl.exe', '-d', distribution, '--cd', linux_root, '--',
                   '/opt/minecraft-agent4/env38/bin/python', '-u',
                   'presentation/wsl_worker38.py', '--index', str(i), '--spec', json.dumps(spec)]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log)
            self.processes.append(proc)
            self.logs.append(log)
            threading.Thread(target=self._read, args=(i, proc), daemon=True).start()

    def _read(self, index, proc):
        try:
            while True:
                self.ready.put((index, pickle.load(proc.stdout), None))
        except Exception as error:
            self.ready.put((index, None, repr(error)))

    def _send(self, index, cmd, data):
        pipe = self.processes[index].stdin
        pickle.dump((cmd, data), pipe, protocol=4)
        pipe.flush()

    def poll(self, waiting, timeout=None):
        deadline = time.monotonic() + (timeout if timeout is not None else 900)
        while True:
            for i in list(self.backlog):
                if i in waiting:
                    return [(i, self.backlog.pop(i))]
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('WSL环境900秒未返回，检查wsl_worker日志')
            i, result, error = self.ready.get(timeout=remaining)
            if error:
                raise RuntimeError(f'WSL worker {i} 退出：{error}；检查wsl_worker_{i}.log')
            if i in waiting:
                return [(i, result)]
            self.backlog[i] = result

    def reset(self, tasks, seeds, records=None):
        for i in range(self.num_envs):
            self._send(i, 'reset', (tasks[i], int(seeds[i]), bool(records and records[i])))
        results, waiting = {}, set(range(self.num_envs))
        while waiting:
            for i, result in self.poll(waiting):
                results[i] = result
                waiting.remove(i)
        return [results[i][0] for i in range(self.num_envs)], [results[i][1] for i in range(self.num_envs)]

    def step_one(self, index, action, next_task, next_seed, next_record=False):
        self._send(index, 'step', (int(action), next_task, int(next_seed), bool(next_record)))

    def close(self):
        for i, proc in enumerate(self.processes):
            if proc.poll() is None:
                try:
                    self._send(i, 'close', None)
                except (OSError, BrokenPipeError):
                    pass
        for proc in self.processes:
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.terminate()
        for log in self.logs:
            log.close()
