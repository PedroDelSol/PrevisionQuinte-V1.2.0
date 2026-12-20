/* Web Worker du moteur embarqué : relaie les messages vers moteur.mjs. */
import { installer } from './moteur.mjs';

const recevoir = installer((message) => postMessage(message));
self.addEventListener('message', (evenement) => recevoir(evenement.data));
postMessage({ type: 'worker-pret' });
