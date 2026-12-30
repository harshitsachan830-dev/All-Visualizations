import React, { useEffect, useRef, useState } from 'react';
import { ArrowDown, ArrowLeft, ArrowRight, ArrowUp, Minus, Orbit, Pause, Plus, RotateCcw } from 'lucide-react';

const defaultCamera = { yaw: -.62, pitch: .63, zoom: 1 };
const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

export function useCamera(initial = defaultCamera, active = true) {
  const [camera, set] = useState(initial);
  const [spinning, setSpinning] = useState(false);
  const drag = useRef(null);
  useEffect(() => { if (!active) setSpinning(false); }, [active]);
  useEffect(() => {
    if (!active || !spinning) return;
    let id, previous;
    const tick = time => {
      if (previous === undefined) previous = time;
      else if (time - previous >= 30) {
        const elapsed = Math.min(65, time - previous);
        previous = time;
        set(current => ({ ...current, yaw: (current.yaw + elapsed * .00032) % (2 * Math.PI) }));
      }
      id = requestAnimationFrame(tick);
    };
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [active, spinning]);
  const rotate = (yaw, pitch = 0) => {
    setSpinning(false);
    set(current => ({ ...current, yaw: current.yaw + yaw, pitch: clamp(current.pitch + pitch, -.2, 1.35) }));
  };
  const zoom = factor => set(current => ({ ...current, zoom: clamp(current.zoom * factor, .56, 1.57) }));
  const reset = () => { setSpinning(false); set(initial); };
  const bindings = {
    onPointerDown: e => {
      if (e.target.closest('[data-plot-hit]')) return;
      setSpinning(false);
      drag.current = { x: e.clientX, y: e.clientY, start: camera };
      e.currentTarget.setPointerCapture(e.pointerId);
    },
    onPointerMove: e => {
      if (!drag.current) return;
      const { x, y, start } = drag.current;
      set({ ...start, yaw: start.yaw + (e.clientX - x) * .009, pitch: clamp(start.pitch - (e.clientY - y) * .008, -.2, 1.35) });
    },
    onPointerUp: () => { drag.current = null; },
    onPointerCancel: () => { drag.current = null; },
  };
  return { camera, rotate, zoom, reset, bindings, spinning, toggleSpin: () => setSpinning(value => !value) };
}

export function projector(camera, domains, { x = 405, y = 215, width = 445, height = 305 } = {}) {
  const cosYaw = Math.cos(camera.yaw), sinYaw = Math.sin(camera.yaw);
  const cosPitch = Math.cos(camera.pitch), sinPitch = Math.sin(camera.pitch);
  return point => {
    const [u, v, w] = point.map((value, index) => {
      const [low, high] = domains[index];
      return (value - low) / (high - low) - .5;
    });
    const h = u * cosYaw - v * sinYaw, depthAxis = u * sinYaw + v * cosYaw;
    return [x + h * camera.zoom * width, y - (w * cosPitch - depthAxis * sinPitch) * camera.zoom * height,
      w * sinPitch + depthAxis * cosPitch];
  };
}

export function CameraTools({ controls }) {
  const { rotate, zoom, reset, spinning, toggleSpin } = controls;
  const buttons = [
    ['Rotate left', ArrowLeft, () => rotate(-.23)], ['Rotate right', ArrowRight, () => rotate(.23)],
    ['Tilt up', ArrowUp, () => rotate(0, .17)], ['Tilt down', ArrowDown, () => rotate(0, -.17)],
    ['Zoom in', Plus, () => zoom(1.15)], ['Zoom out', Minus, () => zoom(1 / 1.15)],
  ];
  return <div className="camera-tools" role="group" aria-label="3D camera">
    <button className="orbit-toggle" type="button" aria-pressed={spinning} onClick={toggleSpin}>
      {spinning ? <Pause size={14}/> : <Orbit size={14}/>} {spinning ? 'Pause rotation' : 'Auto-rotate'}</button>
    {buttons.map(([name, Icon, action]) => <button key={name} type="button" onClick={action} aria-label={name} title={name}><Icon size={14}/></button>)}
    <button type="button" onClick={reset} title="Reset camera" aria-label="Reset camera"><RotateCcw size={14}/></button>
  </div>;
}
