// Runs one model-written script. The script's only way to do anything is `tools.<name>(args)`,
// which asks the Python host over stdout and waits for the answer on stdin.
import readline from "node:readline";
import vm from "node:vm";

const pending = new Map();
const logs = [];
let nextId = 0;
let started = false;

const send = (message) => process.stdout.write(JSON.stringify(message) + "\n");
const finish = (message) => {
  send({ ...message, logs });
  process.exit(0);
};

function start(code) {
  const tools = new Proxy(
    {},
    {
      get: (_, name) => (args = {}) =>
        new Promise((resolve, reject) => {
          const id = ++nextId;
          pending.set(id, { resolve, reject });
          send({ id, tool: String(name), args });
        }),
    },
  );
  const console = { log: (...parts) => logs.push(parts.map(String).join(" ")) };
  // No require, process, fetch or import in scope. This keeps honest scripts tidy; it is not
  // a security boundary (the host wraps this process in an OS sandbox for that).
  const context = vm.createContext({ tools, console });
  let running;
  try {
    running = vm.runInContext(`(async () => {\n${code}\n})()`, context, { timeout: 5000 });
  } catch (error) {
    finish({ error: String(error) });
  }
  running.then(
    (value) => finish({ done: value === undefined ? null : value }),
    (error) => finish({ error: String((error && error.message) || error) }),
  );
}

readline.createInterface({ input: process.stdin }).on("line", (line) => {
  const message = JSON.parse(line);
  if (!started) {
    started = true;
    start(message.code);
    return;
  }
  const waiting = pending.get(message.id);
  pending.delete(message.id);
  if (message.error !== undefined) waiting.reject(new Error(message.error));
  else waiting.resolve(message.result);
});
