// اجرای مدل زبانی در Worker تا رابط کاربری و انیمیشن آواتار روان بماند
import {WebWorkerMLCEngineHandler} from '@mlc-ai/web-llm';

const handler = new WebWorkerMLCEngineHandler();
self.onmessage = (msg: MessageEvent) => handler.onmessage(msg);
