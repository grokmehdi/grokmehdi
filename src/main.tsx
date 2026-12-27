import {createRoot} from 'react-dom/client';
import App from './App.tsx';
import './index.css';

// MediaPipe/TFLite WASM binds console.error for stderr and prints benign INFO lines there.
const originalConsoleError = console.error.bind(console);
console.error = (...args: unknown[]) => {
  const first = args[0];
  if (typeof first === 'string') {
    const text = first.trimStart();
    if (/^INFO:\s/.test(text) || /^I\d{4}\s+\d{2}:\d{2}:\d{2}/.test(text)) {
      console.info(...args);
      return;
    }
  }
  originalConsoleError(...args);
};

createRoot(document.getElementById('root')!).render(<App />);
