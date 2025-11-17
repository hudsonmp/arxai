'use client';

import { useState, useEffect, useRef } from 'react';
import { supabase } from '@/lib/supabase';

interface PaperResult {
  id: string;
  title: string;
  authors?: string[];
  venue?: string;
  year?: number;
  relevance_score?: number;
  annotatedUrl?: string;
  originalUrl?: string;
  status: 'researching' | 'annotating' | 'complete';
}

interface Stats {
  papers_found: number;
  papers_annotating: number;
  papers_complete: number;
  papers_with_pdf: number;
  rate_limit_hits: number;
}

interface StoragePaper {
  id: string;
  originalUrl: string | null;
  annotatedUrl: string | null;
  createdAt: string;
  hasOriginal: boolean;
  hasAnnotated: boolean;
}

interface LiteratureReviewViewerProps {
  seedPapers: Array<{ id: string; title: string }>;
  maxPapers: number;
  topK: number;
  promptQuery?: string;
  storagePapers?: StoragePaper[];
  onClose: () => void;
}

export default function LiteratureReviewViewer({
  seedPapers,
  maxPapers,
  topK,
  promptQuery,
  storagePapers = [],
  onClose,
}: LiteratureReviewViewerProps) {
  const [papers, setPapers] = useState<PaperResult[]>([]);
  const [currentIndex, setCurrentIndex] = useState(0);
  const [showAnnotated, setShowAnnotated] = useState(true); // true = side by side, false = original only
  const [isComplete, setIsComplete] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [stats, setStats] = useState<Stats | null>(null);
  const [viewingStoragePapers, setViewingStoragePapers] = useState(false);
  const [currentStorageIndex, setCurrentStorageIndex] = useState(0);
  const eventSourceRef = useRef<EventSource | null>(null);

  // Filter storage papers to only those with annotated PDFs
  const annotatedStoragePapers = storagePapers.filter(p => p.hasAnnotated && p.annotatedUrl);

  // Check for PDFs in storage when papers are annotating or complete
  useEffect(() => {
    const checkStorageForPDFs = async () => {
      for (const paper of papers) {
        // Only check for annotated PDFs when paper is annotating or complete
        if ((paper.status === 'annotating' || paper.status === 'complete') && !paper.annotatedUrl) {
          try {
            const annotatedUrl = supabase.storage
              .from('arxai-annotated')
              .getPublicUrl(`${paper.id}.pdf`).data.publicUrl;
            
            // Check if file actually exists by trying to fetch it
            const response = await fetch(annotatedUrl, { method: 'HEAD' });
            if (response.ok) {
              console.log(`✅ Found annotated PDF for ${paper.id}`);
              setPapers((prev) =>
                prev.map((p) =>
                  p.id === paper.id ? { ...p, annotatedUrl } : p
                )
              );
            }
          } catch (err) {
            // PDF doesn't exist yet, that's okay
            console.log(`⏳ No annotated PDF yet for ${paper.id}`);
          }
        }

        // Check for original PDF only if annotating/complete and we don't have it yet
        if ((paper.status === 'annotating' || paper.status === 'complete') && !paper.originalUrl) {
          try {
            const originalUrl = supabase.storage
              .from('arxai-originals')
              .getPublicUrl(`${paper.id}.pdf`).data.publicUrl;
            
            const response = await fetch(originalUrl, { method: 'HEAD' });
            if (response.ok) {
              console.log(`✅ Found original PDF for ${paper.id}`);
              setPapers((prev) =>
                prev.map((p) =>
                  p.id === paper.id ? { ...p, originalUrl } : p
                )
              );
            }
          } catch (err) {
            // PDF doesn't exist yet
          }
        }
      }
    };

    // Only poll if there are papers in annotating or complete state
    const hasAnnotatingPapers = papers.some(p => p.status === 'annotating' || p.status === 'complete');
    if (hasAnnotatingPapers) {
      checkStorageForPDFs();
      // Poll every 2 seconds to check for new PDFs during annotation
      const interval = setInterval(checkStorageForPDFs, 2000);
      return () => clearInterval(interval);
    }
  }, [papers]);

  useEffect(() => {
    // Build query params
    const params = new URLSearchParams();
    params.append('seed_papers', JSON.stringify(seedPapers));
    params.append('max_papers', maxPapers.toString());
    params.append('top_k', topK.toString());
    if (promptQuery) {
      params.append('prompt_query', promptQuery);
    }
    
    const streamUrl = `/api/literature-review/stream?${params.toString()}`;
    console.log('🚀 Starting SSE connection to:', streamUrl);
    console.log('📋 Seed papers:', seedPapers);
    
    // Start SSE connection
    const eventSource = new EventSource(streamUrl);

    eventSourceRef.current = eventSource;

    eventSource.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        console.log('📥 Received SSE event:', data.type, data);
        
        if (data.type === 'started' || data.type === 'status') {
          // Handle status messages - just log them for now
          console.log('📊 Status:', data.message);
        } else if (data.type === 'paper_researching') {
          setPapers((prev) => {
            const existing = prev.find((p) => p.id === data.paper_id);
            if (existing) return prev;
            return [
              ...prev,
              {
                id: data.paper_id,
                title: data.title || 'Loading...',
                authors: data.authors,
                venue: data.venue,
                year: data.year,
                relevance_score: data.relevance_score,
                status: 'researching',
              },
            ];
          });
        } else if (data.type === 'paper_original_ready') {
          // Original PDF is ready - show it immediately
          setPapers((prev) =>
            prev.map((p) =>
              p.id === data.paper_id
                ? { ...p, originalUrl: data.original_url }
                : p
            )
          );
        } else if (data.type === 'paper_annotating') {
          setPapers((prev) =>
            prev.map((p) =>
              p.id === data.paper_id
                ? { ...p, status: 'annotating' }
                : p
            )
          );
        } else if (data.type === 'paper_complete') {
          setPapers((prev) => {
            const updated = prev.map((p) =>
              p.id === data.paper_id
                ? {
                    ...p,
                    status: 'complete',
                    annotatedUrl: data.annotated_url,
                    originalUrl: data.original_url || p.originalUrl, // Keep original if provided
                  }
                : p
            );
            // Auto-switch to the newly completed paper
            const paperIndex = updated.findIndex((p) => p.id === data.paper_id);
            if (paperIndex >= 0 && updated[paperIndex].status === 'complete') {
              setCurrentIndex(paperIndex);
              // Auto-switch to annotated view when ready
              setShowAnnotated(true);
            }
            return updated;
          });
        } else if (data.type === 'stats') {
          setStats(data.stats);
        } else if (data.type === 'complete') {
          setIsComplete(true);
          if (data.stats) {
            setStats(data.stats);
          }
          eventSource.close();
        } else if (data.type === 'error') {
          setError(data.message);
          eventSource.close();
        }
      } catch (err) {
        console.error('Error parsing SSE data:', err);
      }
    };

    eventSource.onopen = () => {
      console.log('✅ SSE connection opened');
    };

    eventSource.onerror = (err) => {
      console.error('❌ SSE error:', err);
      console.error('EventSource readyState:', eventSource.readyState);
      // EventSource.readyState: 0 = CONNECTING, 1 = OPEN, 2 = CLOSED
      if (eventSource.readyState === EventSource.CLOSED) {
        setError('Connection closed. The server may have stopped responding.');
      } else {
        setError('Connection error. Please check if the Python API is running on port 8000.');
      }
    };

    return () => {
      eventSource.close();
    };
  }, [seedPapers, maxPapers, topK, promptQuery]);

  const goToNext = () => {
    if (viewingStoragePapers) {
      if (currentStorageIndex < annotatedStoragePapers.length - 1) {
        setCurrentStorageIndex(currentStorageIndex + 1);
      }
    } else {
      if (currentIndex < papers.length - 1) {
        setCurrentIndex(currentIndex + 1);
      }
    }
  };

  const goToPrevious = () => {
    if (viewingStoragePapers) {
      if (currentStorageIndex > 0) {
        setCurrentStorageIndex(currentStorageIndex - 1);
      }
    } else {
      if (currentIndex > 0) {
        setCurrentIndex(currentIndex - 1);
      }
    }
  };

  // Initialize: if no papers are being researched yet but we have annotated storage papers, show them
  useEffect(() => {
    if (papers.length === 0 && annotatedStoragePapers.length > 0 && !viewingStoragePapers) {
      setViewingStoragePapers(true);
    } else if (papers.length > 0 && viewingStoragePapers) {
      setViewingStoragePapers(false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [papers.length, annotatedStoragePapers.length]);

  const currentStoragePaper = annotatedStoragePapers[currentStorageIndex];

  const currentPaper = papers[currentIndex];
  const completedPapers = papers.filter((p) => p.status === 'complete');

  return (
    <div className="fixed inset-0 bg-gradient-to-br from-slate-50 to-slate-100 z-50 flex flex-col">
      {/* Header */}
      <header className="px-8 py-6 bg-white/80 backdrop-blur-sm border-b border-slate-200">
        <div className="flex items-center justify-between">
          <div>
            <h1 className="text-2xl font-bold text-slate-900">
              📚 Literature Review in Progress
            </h1>
            <p className="text-sm text-slate-600 mt-1">
              {viewingStoragePapers
                ? `Viewing annotated PDFs from storage (${annotatedStoragePapers.length} available)`
                : isComplete
                ? `Review complete! Found ${completedPapers.length} papers`
                : stats
                ? `Found ${stats.papers_found} papers • ${stats.papers_with_pdf} PDFs ready • ${stats.papers_complete} annotated`
                : `Researching papers... (${papers.length} found so far)`}
            </p>
          </div>
          <button
            onClick={onClose}
            className="px-4 py-2 text-gray-700 bg-gray-100 rounded-lg hover:bg-gray-200 transition-colors font-medium"
          >
            Close
          </button>
        </div>
      </header>

      {/* Progress Bar */}
      {!isComplete && (
        <div className="px-8 py-3 bg-white/60 backdrop-blur-sm border-b border-slate-200">
          <div className="flex items-center gap-4">
            <div className="flex-1">
              <div className="h-2 bg-gray-200 rounded-full overflow-hidden">
                <div
                  className="h-full bg-blue-600 transition-all duration-300"
                  style={{
                    width: `${(completedPapers.length / topK) * 100}%`,
                  }}
                />
              </div>
            </div>
            <div className="text-sm font-medium text-gray-700">
              {completedPapers.length} / {topK} papers annotated
            </div>
          </div>
        </div>
      )}

      {/* Error Message */}
      {error && (
        <div className="px-8 py-4 bg-red-50 border-b border-red-200">
          <p className="text-red-800 text-sm">{error}</p>
        </div>
      )}

      {/* Main Content */}
      <div className="flex-1 flex overflow-hidden">
        {/* Sidebar - Paper List */}
        <div className="w-80 bg-white/60 backdrop-blur-sm border-r border-slate-200 overflow-y-auto">
          <div className="p-4">
            <h2 className="text-sm font-semibold text-gray-700 mb-3">
              Papers Being Researched
            </h2>
            <div className="space-y-2">
              {papers.map((paper, index) => (
                <div
                  key={paper.id}
                  onClick={() => setCurrentIndex(index)}
                  className={`p-3 rounded-lg cursor-pointer transition-all ${
                    index === currentIndex
                      ? 'bg-blue-100 border-2 border-blue-500'
                      : 'bg-gray-50 border border-gray-200 hover:bg-gray-100'
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex-1 min-w-0">
                      <p className="text-sm font-medium text-gray-900 line-clamp-2">
                        {paper.title}
                      </p>
                      {paper.authors && paper.authors.length > 0 && (
                        <p className="text-xs text-gray-600 mt-1">
                          {paper.authors.slice(0, 2).join(', ')}
                        </p>
                      )}
                    </div>
                    <div className="flex-shrink-0">
                      {paper.status === 'researching' && (
                        <div className="w-2 h-2 bg-yellow-500 rounded-full animate-pulse" />
                      )}
                      {paper.status === 'annotating' && (
                        <div className="w-2 h-2 bg-blue-500 rounded-full animate-pulse" />
                      )}
                      {paper.status === 'complete' && (
                        <div className="w-2 h-2 bg-green-500 rounded-full" />
                      )}
                    </div>
                  </div>
                </div>
              ))}
            </div>
            
            {/* Papers in Storage Section */}
            {annotatedStoragePapers.length > 0 && (
              <div className="mt-6 pt-6 border-t border-slate-300">
                <h2 className="text-sm font-semibold text-gray-700 mb-3">
                  Annotated PDFs ({annotatedStoragePapers.length})
                </h2>
                <div className="space-y-2">
                  {annotatedStoragePapers.map((paper, index) => (
                    <div
                      key={paper.id}
                      onClick={() => {
                        setViewingStoragePapers(true);
                        setCurrentStorageIndex(index);
                      }}
                      className={`p-3 rounded-lg cursor-pointer transition-all ${
                        viewingStoragePapers && index === currentStorageIndex
                          ? 'bg-blue-100 border-2 border-blue-500'
                          : 'bg-gray-50 border border-gray-200 hover:bg-gray-100'
                      }`}
                    >
                      <div className="flex items-start justify-between gap-2">
                        <div className="flex-1 min-w-0">
                          <p className="text-sm font-medium text-gray-900 line-clamp-2">
                            {paper.id}
                          </p>
                          <div className="flex flex-wrap gap-1 mt-1">
                            {paper.hasOriginal && (
                              <span className="px-1.5 py-0.5 bg-gray-200 rounded text-xs text-gray-600">
                                Original
                              </span>
                            )}
                            {paper.hasAnnotated && (
                              <span className="px-1.5 py-0.5 bg-blue-100 text-blue-700 rounded text-xs">
                                ✨ Annotated
                              </span>
                            )}
                          </div>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>

        {/* PDF Viewer */}
        <div className="flex-1 flex flex-col overflow-hidden">
          {/* Show storage papers viewer when no papers are being researched yet */}
          {viewingStoragePapers && currentStoragePaper ? (
            <>
              {/* Controls Bar */}
              <div className="px-8 py-4 bg-white/60 backdrop-blur-sm border-b border-slate-200">
                <div className="flex items-center justify-between gap-4">
                  {/* Navigation */}
                  <div className="flex gap-2">
                    <button
                      onClick={goToPrevious}
                      disabled={currentStorageIndex === 0}
                      className="px-4 py-2 bg-slate-900 text-white rounded-lg hover:bg-slate-700 disabled:opacity-30 disabled:cursor-not-allowed transition-all text-sm font-medium flex items-center gap-2"
                    >
                      ← Previous
                    </button>
                    <button
                      onClick={goToNext}
                      disabled={currentStorageIndex >= annotatedStoragePapers.length - 1}
                      className="px-4 py-2 bg-slate-900 text-white rounded-lg hover:bg-slate-700 disabled:opacity-30 disabled:cursor-not-allowed transition-all text-sm font-medium flex items-center gap-2"
                    >
                      Next →
                    </button>
                  </div>

                  {/* Paper Info */}
                  <div className="flex items-center gap-3 bg-slate-100 rounded-lg p-1">
                    <span className="px-4 py-2 text-sm font-medium text-slate-600">
                      ✨ Annotated PDF
                    </span>
                  </div>

                  {/* Download */}
                  <div className="flex gap-2">
                    <a
                      href={currentStoragePaper.annotatedUrl || ''}
                      download
                      className="px-4 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 transition-all text-sm font-medium"
                    >
                      Download PDF
                    </a>
                  </div>
                </div>
                <div className="mt-2 text-xs text-gray-600">
                  {currentStorageIndex + 1} of {annotatedStoragePapers.length} • {currentStoragePaper.id}
                </div>
              </div>

              {/* PDF Display */}
              <div className="flex-1 px-8 py-6 overflow-hidden">
                {currentStoragePaper.annotatedUrl && (
                  <div className="h-full bg-white rounded-2xl shadow-2xl border border-blue-300 overflow-hidden flex flex-col">
                    <div className="px-4 py-2 bg-blue-50 border-b border-blue-300 flex items-center justify-between">
                      <h3 className="text-sm font-semibold text-blue-700">✨ Annotated PDF</h3>
                    </div>
                    <div className="flex-1 overflow-hidden">
                      <iframe
                        src={currentStoragePaper.annotatedUrl}
                        className="w-full h-full border-0"
                        title="Annotated PDF"
                      />
                    </div>
                  </div>
                )}
              </div>
            </>
          ) : currentPaper && (currentPaper.originalUrl || currentPaper.annotatedUrl || currentPaper.status === 'annotating' || currentPaper.status === 'complete') ? (
            <>
              {/* Controls Bar */}
              <div className="px-8 py-4 bg-white/60 backdrop-blur-sm border-b border-slate-200">
                <div className="flex items-center justify-between gap-4">
                  {/* Navigation */}
                  <div className="flex gap-2">
                    <button
                      onClick={goToPrevious}
                      disabled={currentIndex === 0}
                      className="px-4 py-2 bg-slate-900 text-white rounded-lg hover:bg-slate-700 disabled:opacity-30 disabled:cursor-not-allowed transition-all text-sm font-medium flex items-center gap-2"
                    >
                      ← Previous
                    </button>
                    <button
                      onClick={goToNext}
                      disabled={currentIndex >= completedPapers.length - 1}
                      className="px-4 py-2 bg-slate-900 text-white rounded-lg hover:bg-slate-700 disabled:opacity-30 disabled:cursor-not-allowed transition-all text-sm font-medium flex items-center gap-2"
                    >
                      Next →
                    </button>
                  </div>

                  {/* Toggle View - Only show when both PDFs are available */}
                  {currentPaper.originalUrl && currentPaper.annotatedUrl && (
                    <div className="flex items-center gap-3 bg-slate-100 rounded-lg p-1">
                      <button
                        onClick={() => setShowAnnotated(false)}
                        className={`px-4 py-2 rounded-md text-sm font-medium transition-all ${
                          !showAnnotated
                            ? 'bg-white text-slate-900 shadow-sm'
                            : 'text-slate-600 hover:text-slate-900'
                        }`}
                      >
                        Original Only
                      </button>
                      <button
                        onClick={() => setShowAnnotated(true)}
                        className={`px-4 py-2 rounded-md text-sm font-medium transition-all ${
                          showAnnotated
                            ? 'bg-white text-slate-900 shadow-sm'
                            : 'text-slate-600 hover:text-slate-900'
                        }`}
                      >
                        Side by Side
                      </button>
                    </div>
                  )}
                  {/* Show toggle for single view mode when only one PDF */}
                  {((currentPaper.originalUrl && !currentPaper.annotatedUrl) || 
                    (!currentPaper.originalUrl && currentPaper.annotatedUrl)) && (
                    <div className="flex items-center gap-3 bg-slate-100 rounded-lg p-1">
                      <span className="px-4 py-2 text-sm font-medium text-slate-600">
                        {currentPaper.annotatedUrl ? '✨ Annotated' : 'Original'}
                      </span>
                    </div>
                  )}

                  {/* Download */}
                  <div className="flex gap-2">
                    <a
                      href={
                        showAnnotated && currentPaper.annotatedUrl
                          ? currentPaper.annotatedUrl
                          : currentPaper.originalUrl || ''
                      }
                      download
                      className="px-4 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 transition-all text-sm font-medium"
                    >
                      Download PDF
                    </a>
                  </div>
                </div>
              </div>

              {/* PDF Display - Side by Side */}
              <div className="flex-1 px-8 py-6 overflow-hidden">
                {currentPaper.originalUrl && currentPaper.annotatedUrl ? (
                  // Show side-by-side when both are available and showAnnotated is true
                  showAnnotated ? (
                    <div className="h-full grid grid-cols-2 gap-4">
                      {/* Original PDF */}
                      <div className="bg-white rounded-2xl shadow-2xl border border-slate-200 overflow-hidden flex flex-col">
                        <div className="px-4 py-2 bg-gray-50 border-b border-slate-200">
                          <h3 className="text-sm font-semibold text-gray-700">Original PDF</h3>
                        </div>
                        <div className="flex-1 overflow-hidden">
                          <iframe
                            src={currentPaper.originalUrl}
                            className="w-full h-full border-0"
                            title="Original PDF"
                          />
                        </div>
                      </div>
                      {/* Annotated PDF */}
                      <div className="bg-white rounded-2xl shadow-2xl border border-blue-300 overflow-hidden flex flex-col">
                        <div className="px-4 py-2 bg-blue-50 border-b border-blue-300">
                          <h3 className="text-sm font-semibold text-blue-700">✨ Annotated PDF</h3>
                        </div>
                        <div className="flex-1 overflow-hidden">
                          <iframe
                            src={currentPaper.annotatedUrl}
                            className="w-full h-full border-0"
                            title="Annotated PDF"
                          />
                        </div>
                      </div>
                    </div>
                  ) : (
                    // Original only view
                    <div className="h-full bg-white rounded-2xl shadow-2xl border border-slate-200 overflow-hidden">
                      <iframe
                        src={currentPaper.originalUrl}
                        className="w-full h-full border-0"
                        title="Original PDF"
                      />
                    </div>
                  )
                ) : currentPaper.annotatedUrl ? (
                  // Show annotated PDF if available (only during/after annotation)
                  <div className="h-full bg-white rounded-2xl shadow-2xl border border-blue-300 overflow-hidden flex flex-col">
                    <div className="px-4 py-2 bg-blue-50 border-b border-blue-300 flex items-center justify-between">
                      <h3 className="text-sm font-semibold text-blue-700">✨ Annotated PDF</h3>
                      {currentPaper.status === 'annotating' && (
                        <span className="text-xs text-blue-600 animate-pulse">
                          Annotating...
                        </span>
                      )}
                    </div>
                    <div className="flex-1 overflow-hidden">
                      <iframe
                        src={currentPaper.annotatedUrl}
                        className="w-full h-full border-0"
                        title="Annotated PDF"
                      />
                    </div>
                  </div>
                ) : currentPaper.originalUrl ? (
                  // Show original PDF if available (during annotation phase)
                  <div className="h-full bg-white rounded-2xl shadow-2xl border border-slate-200 overflow-hidden flex flex-col">
                    <div className="px-4 py-2 bg-gray-50 border-b border-slate-200 flex items-center justify-between">
                      <h3 className="text-sm font-semibold text-gray-700">Original PDF</h3>
                      {currentPaper.status === 'annotating' && (
                        <span className="text-xs text-gray-600 animate-pulse">
                          Annotating...
                        </span>
                      )}
                    </div>
                    <div className="flex-1 overflow-hidden">
                      <iframe
                        src={currentPaper.originalUrl}
                        className="w-full h-full border-0"
                        title="Original PDF"
                      />
                    </div>
                  </div>
                ) : (
                  // Loading state during annotation
                  <div className="h-full flex items-center justify-center">
                    <div className="text-center">
                      <div className="inline-block animate-spin rounded-full h-16 w-16 border-4 border-slate-200 border-t-blue-600 mb-6"></div>
                      <p className="text-slate-700 text-lg font-medium">
                        {currentPaper.status === 'annotating' ? 'Annotating PDF...' : 'Preparing annotation...'}
                      </p>
                      <p className="text-slate-500 text-sm mt-2">{currentPaper.title}</p>
                      <p className="text-slate-400 text-xs mt-2">Waiting for PDF to be uploaded...</p>
                    </div>
                  </div>
                )}
              </div>
            </>
          ) : (
            <div className="flex-1 flex items-center justify-center">
              <div className="text-center">
                {currentPaper?.status === 'researching' && (
                  <>
                    <div className="inline-block animate-spin rounded-full h-16 w-16 border-4 border-slate-200 border-t-blue-600 mb-6"></div>
                    <p className="text-slate-700 text-lg font-medium">Researching paper...</p>
                    <p className="text-slate-500 text-sm mt-2">{currentPaper.title}</p>
                    {currentPaper.relevance_score && (
                      <p className="text-slate-400 text-xs mt-1">
                        Relevance: {currentPaper.relevance_score.toFixed(4)}
                      </p>
                    )}
                  </>
                )}
                {currentPaper?.status === 'annotating' && (
                  <>
                    <div className="inline-block animate-spin rounded-full h-16 w-16 border-4 border-slate-200 border-t-blue-600 mb-6"></div>
                    <p className="text-slate-700 text-lg font-medium">Annotating PDF...</p>
                    <p className="text-slate-500 text-sm mt-2">{currentPaper.title}</p>
                    {currentPaper.originalUrl && (
                      <p className="text-slate-400 text-xs mt-1">
                        Original PDF available - annotation in progress
                      </p>
                    )}
                  </>
                )}
                {!currentPaper && !viewingStoragePapers && (
                  <>
                    {annotatedStoragePapers.length > 0 ? (
                      <>
                        <p className="text-slate-700 text-lg font-medium">No papers being researched yet</p>
                        <p className="text-slate-500 text-sm mt-2">
                          Select an annotated PDF from storage to view, or wait for research to begin
                        </p>
                        <button
                          onClick={() => {
                            setViewingStoragePapers(true);
                            setCurrentStorageIndex(0);
                          }}
                          className="mt-4 px-4 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 transition-colors text-sm font-medium"
                        >
                          View Annotated PDFs ({annotatedStoragePapers.length})
                        </button>
                      </>
                    ) : (
                      <>
                        <div className="inline-block animate-spin rounded-full h-16 w-16 border-4 border-slate-200 border-t-blue-600 mb-6"></div>
                        <p className="text-slate-700 text-lg font-medium">Starting literature review...</p>
                        <p className="text-slate-500 text-sm mt-2">
                          {papers.length === 0 
                            ? 'Waiting for papers to be discovered...' 
                            : `Found ${papers.length} paper${papers.length !== 1 ? 's' : ''} - select one from the sidebar`}
                        </p>
                        {papers.length > 0 && (
                          <button
                            onClick={() => setCurrentIndex(0)}
                            className="mt-4 px-4 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 transition-colors text-sm font-medium"
                          >
                            View First Paper
                          </button>
                        )}
                      </>
                    )}
                  </>
                )}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

