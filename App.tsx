
import React, { useState, useRef, useCallback, useEffect } from 'react';
import { GoogleGenAI, LiveSession, LiveServerMessage, Modality } from '@google/genai';
import { AppStatus } from './types';
import { decode, decodeAudioData, createPcmBlob } from './utils/audio';

// Constants
const INPUT_SAMPLE_RATE = 16000;
const OUTPUT_SAMPLE_RATE = 24000;
const MODEL_NAME = 'gemini-2.5-flash-native-audio-preview-09-2025';

interface StatusIndicatorProps {
  status: AppStatus;
}

const StatusIndicator: React.FC<StatusIndicatorProps> = ({ status }) => {
  let text = 'Ready to start';
  let bgColor = 'bg-gray-500';

  switch (status) {
    case AppStatus.CONNECTING:
      text = 'Connecting...';
      bgColor = 'bg-yellow-500 animate-pulse';
      break;
    case AppStatus.CONNECTED:
      text = 'Connected & Listening';
      bgColor = 'bg-green-500 animate-pulse';
      break;
    case AppStatus.ERROR:
      text = 'Connection Error';
      bgColor = 'bg-red-500';
      break;
    case AppStatus.IDLE:
    default:
      text = 'Ready to Start';
      bgColor = 'bg-blue-500';
      break;
  }

  return (
    <div className="flex items-center justify-center space-x-2 mb-6">
      <div className={`w-3 h-3 rounded-full ${bgColor}`}></div>
      <span className="text-gray-300">{text}</span>
    </div>
  );
};

interface ControlButtonProps {
  onClick: () => void;
  disabled?: boolean;
  className?: string;
  children: React.ReactNode;
}

const ControlButton: React.FC<ControlButtonProps> = ({ onClick, disabled, className, children }) => {
  return (
    <button
      onClick={onClick}
      disabled={disabled}
      className={`px-6 py-3 rounded-full font-semibold text-white transition-all duration-300 focus:outline-none focus:ring-4 focus:ring-opacity-50 disabled:opacity-50 disabled:cursor-not-allowed flex items-center justify-center space-x-2 ${className}`}
    >
      {children}
    </button>
  );
};

export default function App() {
  const [status, setStatus] = useState<AppStatus>(AppStatus.IDLE);
  
  const sessionPromiseRef = useRef<Promise<LiveSession> | null>(null);
  const sourcesRef = useRef<Set<AudioBufferSourceNode>>(new Set());
  const nextStartTimeRef = useRef<number>(0);
  
  const inputAudioContextRef = useRef<AudioContext | null>(null);
  const outputAudioContextRef = useRef<AudioContext | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const scriptProcessorRef = useRef<ScriptProcessorNode | null>(null);

  const handleSilence = useCallback(() => {
    sourcesRef.current.forEach(source => {
      source.stop();
    });
    sourcesRef.current.clear();
    nextStartTimeRef.current = 0;
  }, []);

  const cleanup = useCallback(() => {
    handleSilence();
    streamRef.current?.getTracks().forEach(track => track.stop());
    scriptProcessorRef.current?.disconnect();
    inputAudioContextRef.current?.close();
    outputAudioContextRef.current?.close();
    
    streamRef.current = null;
    scriptProcessorRef.current = null;
    inputAudioContextRef.current = null;
    outputAudioContextRef.current = null;
    sessionPromiseRef.current = null;

    setStatus(AppStatus.IDLE);
  }, [handleSilence]);

  const handleStop = useCallback(async () => {
    if (sessionPromiseRef.current) {
        try {
            const session = await sessionPromiseRef.current;
            session.close();
        } catch (error) {
            console.error("Error closing session:", error);
        }
    }
    cleanup();
  }, [cleanup]);

  const handleStart = useCallback(async () => {
    setStatus(AppStatus.CONNECTING);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;

      // Fix: Cast window to `any` to access vendor-prefixed `webkitAudioContext` without TypeScript errors.
      const AudioContext = window.AudioContext || (window as any).webkitAudioContext;
      inputAudioContextRef.current = new AudioContext({ sampleRate: INPUT_SAMPLE_RATE });
      outputAudioContextRef.current = new AudioContext({ sampleRate: OUTPUT_SAMPLE_RATE });
      
      const ai = new GoogleGenAI({ apiKey: process.env.API_KEY as string });
      
      sessionPromiseRef.current = ai.live.connect({
        model: MODEL_NAME,
        callbacks: {
          onopen: () => {
            const source = inputAudioContextRef.current!.createMediaStreamSource(stream);
            const scriptProcessor = inputAudioContextRef.current!.createScriptProcessor(4096, 1, 1);
            scriptProcessorRef.current = scriptProcessor;

            scriptProcessor.onaudioprocess = (audioProcessingEvent) => {
              const inputData = audioProcessingEvent.inputBuffer.getChannelData(0);
              const pcmBlob = createPcmBlob(inputData);
              // Fix: Per Gemini API guidelines, use optional chaining on the session promise to prevent race conditions when sending data.
              sessionPromiseRef.current?.then((session) => {
                session.sendRealtimeInput({ media: pcmBlob });
              });
            };
            source.connect(scriptProcessor);
            scriptProcessor.connect(inputAudioContextRef.current!.destination);
          },
          onmessage: async (message: LiveServerMessage) => {
            const base64EncodedAudioString = message.serverContent?.modelTurn?.parts[0]?.inlineData.data;
            if (base64EncodedAudioString && outputAudioContextRef.current) {
              const audioData = decode(base64EncodedAudioString);
              const audioBuffer = await decodeAudioData(audioData, outputAudioContextRef.current, OUTPUT_SAMPLE_RATE, 1);
              
              const source = outputAudioContextRef.current.createBufferSource();
              source.buffer = audioBuffer;
              source.connect(outputAudioContextRef.current.destination);

              source.addEventListener('ended', () => {
                sourcesRef.current.delete(source);
              });
              
              nextStartTimeRef.current = Math.max(nextStartTimeRef.current, outputAudioContextRef.current.currentTime);
              source.start(nextStartTimeRef.current);
              nextStartTimeRef.current += audioBuffer.duration;
              sourcesRef.current.add(source);
            }

            if (message.serverContent?.interrupted) {
              handleSilence();
            }
          },
          onerror: (e: ErrorEvent) => {
            console.error('Connection error:', e);
            setStatus(AppStatus.ERROR);
            cleanup();
          },
          onclose: (e: CloseEvent) => {
            cleanup();
          },
        },
        config: {
          responseModalities: [Modality.AUDIO],
          systemInstruction: 'You are an extremely chatty person, who talks a lot and loves to elaborate on every topic.',
        },
      });

      await sessionPromiseRef.current;
      setStatus(AppStatus.CONNECTED);

    } catch (error) {
      console.error('Failed to start conversation:', error);
      setStatus(AppStatus.ERROR);
      cleanup();
    }
  }, [cleanup, handleSilence]);
  
  useEffect(() => {
    return () => {
      handleStop();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const isConnected = status === AppStatus.CONNECTED;
  const isConnecting = status === AppStatus.CONNECTING;
  const isIdle = status === AppStatus.IDLE || status === AppStatus.ERROR;

  return (
    <div className="min-h-screen bg-gray-900 flex flex-col items-center justify-center p-4">
      <div className="w-full max-w-md mx-auto text-center">
        <div className="mb-4">
          <h1 className="text-4xl font-bold text-white">Gemini Live</h1>
          <p className="text-lg text-gray-400">Your Chatty AI Companion</p>
        </div>
        
        <div className="bg-gray-800 rounded-2xl p-8 shadow-2xl border border-gray-700">
          <StatusIndicator status={status} />
          <div className="flex items-center justify-center space-x-4">
            {isIdle ? (
              <ControlButton onClick={handleStart} className="bg-blue-600 hover:bg-blue-700 focus:ring-blue-500">
                <svg xmlns="http://www.w3.org/2000/svg" className="h-6 w-6" fill="none" viewBox="0 0 24 24" stroke="currentColor"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 11a7 7 0 01-7 7m0 0a7 7 0 01-7-7m7 7v4m0 0H8m4 0h4m-4-8a3 3 0 01-3-3V5a3 3 0 116 0v6a3 3 0 01-3 3z" /></svg>
                <span>Start Conversation</span>
              </ControlButton>
            ) : (
              <ControlButton onClick={handleStop} disabled={isConnecting} className="bg-red-600 hover:bg-red-700 focus:ring-red-500">
                {isConnecting ? (
                  <>
                    <svg className="animate-spin -ml-1 mr-3 h-5 w-5 text-white" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24"><circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle><path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path></svg>
                    <span>Connecting...</span>
                  </>
                ) : (
                   <>
                    <svg xmlns="http://www.w3.org/2000/svg" className="h-6 w-6" fill="none" viewBox="0 0 24 24" stroke="currentColor"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M21 12a9 9 0 11-18 0 9 9 0 0118 0z" /><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 10h.01M15 10h.01M9 14h6" /></svg>
                    <span>Stop Conversation</span>
                   </>
                )}
              </ControlButton>
            )}

            <ControlButton onClick={handleSilence} disabled={!isConnected} className="bg-gray-600 hover:bg-gray-700 focus:ring-gray-500">
              <svg xmlns="http://www.w3.org/2000/svg" className="h-6 w-6" fill="none" viewBox="0 0 24 24" stroke="currentColor"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5.586 15H4a1 1 0 01-1-1v-4a1 1 0 011-1h1.586l4.707-4.707C10.923 3.663 12 4.109 12 5v14c0 .891-1.077 1.337-1.707.707L5.586 15z" clipRule="evenodd" /><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M17 14l-4-4m0 4l4-4" /></svg>
              <span>Silence</span>
            </ControlButton>
          </div>
        </div>
        <footer className="mt-8 text-gray-500 text-sm">
          <p>Click "Start Conversation" and begin speaking.</p>
          <p>The AI will respond in real-time.</p>
        </footer>
      </div>
    </div>
  );
}
