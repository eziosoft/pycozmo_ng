/**
 * Browser actions — the browser half of the "Browser action" seam from
 * CONTEXT.md: a named function per command the viewer sends to the library,
 * over one shared WebSocket owned here. MsgRouter.ACTIONS is the library
 * half; MESSAGE_TYPES is this side's wire vocabulary and is contract-
 * tested against the router (tests/test_browser_actions.py).
 *
 * Interface — everything a caller must know:
 *
 *   const actions = createActions({ url, onOpen, onClose, onMessage });
 *   actions.connect()
 *   actions.navigateTo(sceneX, sceneZ)   // double-click ground navigation
 *   actions.cancelNavigation()
 *   actions.approachCube(cubeId)
 *   actions.dock()
 *   actions.say(text)
 *   actions.setTestMode(enabled)
 *   actions.setAstar(enabled)
 *   actions.setCameraSettings(settings)  // dict without the "type" key
 *   actions.setControlKeys(keys)         // Set or array of held keys
 *   MESSAGE_TYPES — the wire types above.
 *
 * Connection, reconnect (2 s), the OPEN guard, JSON serialization and
 * failure logging are implementation, not interface.
 */

export const MESSAGE_TYPES = Object.freeze([
  'control',
  'navigate_to',
  'navigate_cancel',
  'approach_cube',
  'dock',
  'camera_settings',
  'say',
  'test_mode',
  'astar_toggle',
]);

export function createActions({ url, onOpen, onClose, onMessage }) {
  let ws = null;

  function connect() {
    ws = new WebSocket(url);
    if (onOpen) ws.onopen = () => onOpen();
    ws.onclose = () => {
      if (onClose) onClose();
      setTimeout(connect, 2000);  // reconnect after any drop
    };
    ws.onerror = () => ws.close();
    if (onMessage) {
      ws.onmessage = (evt) => {
        try {
          onMessage(JSON.parse(evt.data));
        } catch (e) {
          console.warn('bad message', e);
        }
      };
    }
  }

  // The one send wrapper — every action goes through it.
  function send(msg) {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    try {
      ws.send(JSON.stringify(msg));
    } catch (e) {
      console.warn(`${msg.type} send failed`, e);
    }
  }

  return {
    connect,
    navigateTo: (sceneX, sceneZ) => send({ type: 'navigate_to', x: sceneX, z: sceneZ }),
    cancelNavigation: () => send({ type: 'navigate_cancel' }),
    approachCube: (cubeId) => send({ type: 'approach_cube', cube_id: cubeId }),
    dock: () => send({ type: 'dock' }),
    say: (text) => send({ type: 'say', text }),
    setTestMode: (enabled) => send({ type: 'test_mode', enabled }),
    setAstar: (enabled) => send({ type: 'astar_toggle', enabled }),
    setCameraSettings: (settings) => send({ type: 'camera_settings', ...settings }),
    setControlKeys: (keys) => send({ type: 'control', keys: Array.from(keys) }),
  };
}
