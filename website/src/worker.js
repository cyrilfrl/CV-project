// Runs Python away from the page so the interface never freezes.
import { loadPyodide } from './pyodide/pyodide.js';

let api = null;
let generation = 0; // bumped to cancel a replay in progress
let replaying = false;
const pending = [];

function sendResult(extra = {}) {
  const out = api.render();
  const message = {
    type: 'result',
    count: api.buffer_size(),
    tracked: api.is_tracked(),
    ...extra,
  };
  if (out) {
    const [bytes, width, height] = out.toJs();
    out.destroy();
    message.image = { data: bytes.buffer, width, height };
    postMessage(message, [bytes.buffer]);
  } else {
    postMessage(message);
  }
}

async function replay() {
  const run = ++generation;
  replaying = true;
  try {
    api.restart();
    const total = api.buffer_size();
    for (let i = 0; i < total; i++) {
      api.replay_frame(i);
      postMessage({ type: 'progress', done: i + 1, total });
      await new Promise((resolve) => setTimeout(resolve)); // let Reset get through
      if (run !== generation) return;
    }
    replaying = false;
    sendResult();
  } catch (error) {
    replaying = false;
    postMessage({ type: 'error', message: String(error) });
  }
}

function handle(msg) {
  try {
    if (msg.type === 'frame') {
      api.add_frame(new Uint8Array(msg.data), msg.width, msg.height);
      sendResult();
    } else if (msg.type === 'options') {
      if (api.set_options(msg.mode, msg.ghosts)) replay();
      else if (replaying) return; // the running replay will show the new option
      else if (api.buffer_size() > 0) sendResult();
      else postMessage({ type: 'result', count: 0, tracked: true });
    } else if (msg.type === 'reset') {
      generation++;
      replaying = false;
      api.reset_buffer();
      sendResult({ cleared: true });
    }
  } catch (error) {
    postMessage({ type: 'error', message: String(error) });
  }
}

onmessage = ({ data }) => (api ? handle(data) : pending.push(data));

try {
  const indexURL = new URL('./pyodide/', import.meta.url).href;
  const pyodide = await loadPyodide({ indexURL });
  await pyodide.loadPackage(['numpy', 'opencv-python'], { messageCallback: () => {} });
  const source = await (await fetch(new URL('./pipeline.py', import.meta.url))).text();
  const module = pyodide.globals;
  pyodide.runPython(source);
  api = Object.fromEntries(
    ['add_frame', 'set_options', 'restart', 'replay_frame', 'reset_buffer', 'buffer_size', 'is_tracked', 'render']
      .map((name) => [name, module.get(name)]),
  );
  postMessage({ type: 'ready', maxFrames: module.get('MAX_FRAMES') });
  pending.splice(0).forEach(handle);
} catch (error) {
  postMessage({ type: 'error', message: `Python failed to start: ${error}` });
}
