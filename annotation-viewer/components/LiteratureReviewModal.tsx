'use client';

import { useState } from 'react';

interface Paper {
  id: string;
  title: string;
  authors?: string[];
  doi?: string;
}

interface LiteratureReviewModalProps {
  seedPapers: Paper[];
  isOpen: boolean;
  onClose: () => void;
  onStart: (params: { maxPapers: number; topK: number; promptQuery?: string }) => void;
}

export default function LiteratureReviewModal({
  seedPapers,
  isOpen,
  onClose,
  onStart,
}: LiteratureReviewModalProps) {
  const [maxPapers, setMaxPapers] = useState<string>('500');
  const [topK, setTopK] = useState<string>('5');
  const [promptQuery, setPromptQuery] = useState<string>('');

  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 bg-black/50 backdrop-blur-sm z-50 flex items-center justify-center p-4">
      <div className="bg-white rounded-2xl shadow-2xl max-w-2xl w-full max-h-[90vh] overflow-y-auto">
        <div className="p-6">
          <div className="flex items-center justify-between mb-6">
            <h2 className="text-2xl font-bold text-gray-900">
              Start Literature Review
            </h2>
            <button
              onClick={onClose}
              className="text-gray-400 hover:text-gray-600 transition-colors"
            >
              <svg className="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
              </svg>
            </button>
          </div>

          <div className="mb-6">
            <h3 className="text-sm font-semibold text-gray-700 mb-3">
              Seed Papers ({seedPapers.length})
            </h3>
            <div className="space-y-2 max-h-48 overflow-y-auto">
              {seedPapers.map((paper) => (
                <div
                  key={paper.id}
                  className="p-3 bg-gray-50 rounded-lg border border-gray-200"
                >
                  <p className="text-sm font-medium text-gray-900 line-clamp-2">
                    {paper.title}
                  </p>
                  {paper.authors && paper.authors.length > 0 && (
                    <p className="text-xs text-gray-600 mt-1">
                      {paper.authors.slice(0, 3).join(', ')}
                      {paper.authors.length > 3 && ` +${paper.authors.length - 3} more`}
                    </p>
                  )}
                </div>
              ))}
            </div>
          </div>

          <div className="space-y-4 mb-6">
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-2">
                Focus Query (Optional)
              </label>
              <textarea
                value={promptQuery}
                onChange={(e) => setPromptQuery(e.target.value)}
                placeholder="e.g., Focus on transformer architectures and attention mechanisms..."
                className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-blue-500 min-h-[80px]"
                rows={3}
              />
              <p className="text-xs text-gray-500 mt-1">
                Specify what aspects to focus on in the literature review
              </p>
            </div>

            <div>
              <label className="block text-sm font-medium text-gray-700 mb-2">
                Maximum Papers to Review
              </label>
              <input
                type="number"
                min="10"
                max="1000"
                value={maxPapers}
                onChange={(e) => setMaxPapers(e.target.value)}
                className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-blue-500"
              />
              <p className="text-xs text-gray-500 mt-1">
                The algorithm will explore up to this many papers
              </p>
            </div>

            <div>
              <label className="block text-sm font-medium text-gray-700 mb-2">
                Top K Results
              </label>
              <input
                type="number"
                min="1"
                max="50"
                value={topK}
                onChange={(e) => setTopK(e.target.value)}
                className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-blue-500"
              />
              <p className="text-xs text-gray-500 mt-1">
                Number of top papers to return and annotate
              </p>
            </div>
          </div>

          <div className="flex gap-3 justify-end">
            <button
              onClick={onClose}
              className="px-4 py-2 text-gray-700 bg-gray-100 rounded-lg hover:bg-gray-200 transition-colors font-medium"
            >
              Cancel
            </button>
            <button
              onClick={() => {
                const maxPapersNum = maxPapers.trim() ? parseInt(maxPapers) || 500 : 500;
                const topKNum = topK.trim() ? parseInt(topK) || 5 : 5;
                onStart({ 
                  maxPapers: maxPapersNum, 
                  topK: topKNum,
                  promptQuery: promptQuery.trim() || undefined
                });
              }}
              className="px-6 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 transition-colors font-medium"
            >
              Start Review
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}

