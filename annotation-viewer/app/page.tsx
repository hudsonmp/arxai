'use client';

import { useState, useEffect } from 'react';
import Logo from '@/components/Logo';
import LiteratureReviewModal from '@/components/LiteratureReviewModal';
import LiteratureReviewViewer from '@/components/LiteratureReviewViewer';

interface Paper {
  id: string;
  title: string;
  authors: string[]; // Array of author names
  authorsString: string; // Comma-separated string for display
  year: number | null;
  venue: string;
  citationCount: number;
  abstract: string;
  url: string | null;
  doi: string | null;
  openAccessPdf?: string | null;
  publicationTypes?: string[];
  fieldsOfStudy?: string[];
}

interface StoragePaper {
  id: string;
  originalUrl: string | null;
  annotatedUrl: string | null;
  createdAt: string;
  hasOriginal: boolean;
  hasAnnotated: boolean;
}

interface SearchFilters {
  yearMin: string;
  yearMax: string;
  authors: string;
  venue: string;
  fieldsOfStudy: string;
  openAccess: boolean;
  doi: string;
  citationCountMin: string;
  sort: 'relevance' | 'year' | 'citationCount';
}

const COMMON_FIELDS_OF_STUDY = [
  'Computer Science',
  'Mathematics',
  'Physics',
  'Biology',
  'Chemistry',
  'Medicine',
  'Engineering',
  'Psychology',
  'Economics',
  'Philosophy',
];

type SidebarSize = 'minimized' | 'normal' | 'maximized';

export default function Home() {
  const [searchQuery, setSearchQuery] = useState('');
  const [papers, setPapers] = useState<Paper[]>([]);
  const [storagePapers, setStoragePapers] = useState<StoragePaper[]>([]);
  const [loadingStorage, setLoadingStorage] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showFilters, setShowFilters] = useState(false);
  const [filters, setFilters] = useState<SearchFilters>({
    yearMin: '',
    yearMax: '',
    authors: '',
    venue: '',
    fieldsOfStudy: '',
    openAccess: false,
    doi: '',
    citationCountMin: '',
    sort: 'relevance',
  });
  
  // Seed paper selection state
  const [selectedSeeds, setSelectedSeeds] = useState<Paper[]>([]);
  const [sidebarSize, setSidebarSize] = useState<SidebarSize>('normal');
  const STORAGE_KEY = 'arxai_selected_seeds';
  
  // Literature review state
  const [showReviewModal, setShowReviewModal] = useState(false);
  const [showReviewViewer, setShowReviewViewer] = useState(false);
  const [reviewParams, setReviewParams] = useState<{ maxPapers: number; topK: number; promptQuery?: string } | null>(null);

  const buildSearchUrl = () => {
    const params = new URLSearchParams();
    params.append('q', searchQuery);
    
    if (filters.yearMin) params.append('yearMin', filters.yearMin);
    if (filters.yearMax) params.append('yearMax', filters.yearMax);
    if (filters.authors) params.append('authors', filters.authors);
    if (filters.venue) params.append('venue', filters.venue);
    if (filters.fieldsOfStudy) params.append('fieldsOfStudy', filters.fieldsOfStudy);
    if (filters.openAccess) params.append('openAccess', 'true');
    if (filters.doi) params.append('doi', filters.doi);
    if (filters.citationCountMin) params.append('citationCountMin', filters.citationCountMin);
    if (filters.sort) params.append('sort', filters.sort);
    
    return `/api/search?${params.toString()}`;
  };

  const handleSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    
    if (!searchQuery.trim()) {
      return;
    }

    setLoading(true);
    setError(null);
    setPapers([]);

    try {
      const url = buildSearchUrl();
      const response = await fetch(url);
      const data = await response.json();
      
      if (!response.ok) {
        if (response.status === 429 || data.rateLimited) {
          setError('Too many requests. Please wait a moment and try again.');
        } else {
          setError(data.error || 'Failed to search papers');
        }
        setPapers([]);
        return;
      }

      setPapers(data.papers || []);
      if (data.papers && data.papers.length === 0) {
        setError('No papers found. Try adjusting your filters.');
      } else {
        setError(null);
      }
    } catch (err: any) {
      setError(err.message || 'An error occurred while searching');
      setPapers([]);
      console.error('Search error:', err);
    } finally {
      setLoading(false);
    }
  };

  const updateFilter = (key: keyof SearchFilters, value: any) => {
    setFilters(prev => ({ ...prev, [key]: value }));
  };

  const clearFilters = () => {
    setFilters({
      yearMin: '',
      yearMax: '',
      authors: '',
      venue: '',
      fieldsOfStudy: '',
      openAccess: false,
      doi: '',
      citationCountMin: '',
      sort: 'relevance',
    });
  };

  const hasActiveFilters = filters.yearMin || filters.yearMax || filters.authors || 
    filters.venue || filters.fieldsOfStudy || filters.openAccess || filters.doi ||
    filters.citationCountMin || 
    filters.sort !== 'relevance';

  // Load papers from Supabase storage on mount
  useEffect(() => {
    const loadStoragePapers = async () => {
      try {
        setLoadingStorage(true);
        const response = await fetch('/api/papers');
        const data = await response.json();
        
        if (response.ok) {
          setStoragePapers(data.papers || []);
        } else {
          console.error('Error loading papers from storage:', data.error);
        }
      } catch (err) {
        console.error('Error loading papers from storage:', err);
      } finally {
        setLoadingStorage(false);
      }
    };
    
    loadStoragePapers();
  }, []);

  // Load selected seeds from localStorage on mount
  useEffect(() => {
    try {
      const stored = localStorage.getItem(STORAGE_KEY);
      if (stored) {
        const parsed = JSON.parse(stored);
        setSelectedSeeds(parsed);
      }
      } catch (err) {
        console.error('Error loading seeds from localStorage:', err);
      }
    }, []);

  // Save selected seeds to localStorage whenever they change
  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(selectedSeeds));
    } catch (err) {
      console.error('Error saving seeds to localStorage:', err);
    }
  }, [selectedSeeds]);

  const addPaperAsSeed = (paper: Paper) => {
    // Check if paper is already selected
    if (!selectedSeeds.find(p => p.id === paper.id)) {
      setSelectedSeeds([...selectedSeeds, paper]);
    }
  };

  const removeSeed = (paperId: string) => {
    setSelectedSeeds(selectedSeeds.filter(p => p.id !== paperId));
  };

  const clearAllSeeds = () => {
    setSelectedSeeds([]);
  };

  const isPaperSelected = (paperId: string) => {
    return selectedSeeds.some(p => p.id === paperId);
  };

  const toggleSidebarSize = () => {
    // Cycle: normal -> maximized -> minimized -> normal
    if (sidebarSize === 'normal') {
      setSidebarSize('maximized');
    } else if (sidebarSize === 'maximized') {
      setSidebarSize('minimized');
    } else {
      setSidebarSize('normal');
    }
  };

  const getSidebarWidth = () => {
    switch (sidebarSize) {
      case 'minimized':
        return 'w-64'; // Fixed narrow width when minimized
      case 'maximized':
        return 'w-full';
      default:
        return 'w-1/3'; // Normal: takes up 1/3 of screen
    }
  };

  const getMainContentWidth = () => {
    if (sidebarSize === 'maximized') {
      return 'w-0 hidden';
    }
    return 'flex-1';
  };

  return (
    <div className="min-h-screen bg-white flex">
      {/* Sidebar for Selected Seed Papers */}
      <div className={`${getSidebarWidth()} border-r border-gray-200 bg-gray-50 flex flex-col transition-all duration-300 overflow-y-auto`}>
        {/* Sidebar Header */}
        <div className="sticky top-0 bg-white border-b border-gray-200 p-4 z-10">
          <div className="flex items-center justify-between mb-2">
            <h2 className={`font-semibold text-gray-900 ${sidebarSize === 'minimized' ? 'text-sm' : 'text-lg'}`}>
              {sidebarSize === 'minimized' ? `Seeds (${selectedSeeds.length})` : `Seed Papers (${selectedSeeds.length})`}
            </h2>
            <div className="flex items-center gap-2">
              {selectedSeeds.length > 0 && (
                <button
                  onClick={clearAllSeeds}
                  className="text-xs text-red-600 hover:text-red-800 px-2 py-1 rounded hover:bg-red-50"
                  title="Clear all seeds"
                >
                  Clear All
                </button>
              )}
              <button
                onClick={toggleSidebarSize}
                className="p-1 text-gray-600 hover:text-gray-900 hover:bg-gray-100 rounded"
                title={sidebarSize === 'maximized' ? 'Minimize' : sidebarSize === 'minimized' ? 'Maximize' : 'Toggle size'}
              >
                {sidebarSize === 'maximized' ? (
                  <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 5l7 7-7 7" />
                  </svg>
                ) : sidebarSize === 'minimized' ? (
                  <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 19l-7-7 7-7" />
                  </svg>
                ) : (
                  <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 6h16M4 12h16M4 18h16" />
                  </svg>
                )}
              </button>
            </div>
          </div>
          {selectedSeeds.length === 0 && (
            <p className="text-sm text-gray-500 mt-2">
              Select papers from search results to use as seeds for literature review
            </p>
          )}
        </div>

        {/* Seed Papers List */}
        <div className="flex-1 p-4 overflow-y-auto">
          {selectedSeeds.length === 0 ? (
            <div className="text-center py-12 text-gray-400">
              <svg className="w-16 h-16 mx-auto mb-4 opacity-50" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
              </svg>
              <p className="text-sm">No seed papers selected yet</p>
            </div>
          ) : (
            <>
              <div className="space-y-3">
                {selectedSeeds.map((paper) => (
                  <div
                    key={paper.id}
                    className="bg-white border border-gray-200 rounded-lg p-4 shadow-sm hover:shadow-md transition-shadow"
                  >
                    <div className="flex items-start justify-between mb-2">
                      <h3 className="text-sm font-semibold text-gray-900 line-clamp-2 flex-1">
                        {paper.title}
                      </h3>
                      <button
                        onClick={() => removeSeed(paper.id)}
                        className="ml-2 text-gray-400 hover:text-red-600 flex-shrink-0"
                        title="Remove seed"
                      >
                        <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
                        </svg>
                      </button>
                    </div>
                    <div className="text-xs text-gray-600 mb-2">
                      <div className="flex flex-wrap gap-2">
                        {paper.authorsString && (
                          <span className="line-clamp-1">{paper.authorsString.split(',')[0]} {paper.authors.length > 1 ? `+${paper.authors.length - 1}` : ''}</span>
                        )}
                        {paper.year && <span>• {paper.year}</span>}
                        {paper.venue && <span>• {paper.venue}</span>}
                      </div>
                    </div>
                    {paper.abstract && sidebarSize !== 'minimized' && (
                      <p className="text-xs text-gray-700 line-clamp-2 mb-2">
                        {paper.abstract}
                      </p>
                    )}
                    {paper.doi && (
                      <span className="text-xs text-gray-500">DOI: {paper.doi}</span>
                    )}
                  </div>
                ))}
              </div>
              
              {/* Start Review Button - directly under seed papers */}
              {sidebarSize !== 'minimized' && (
                <div className="mt-4 pt-4 border-t border-gray-200">
                  <button
                    onClick={() => setShowReviewModal(true)}
                    disabled={selectedSeeds.length === 0}
                    className="w-full bg-blue-600 text-white px-4 py-2 rounded-lg hover:bg-blue-700 transition-colors font-medium disabled:bg-gray-400 disabled:cursor-not-allowed"
                  >
                    Start Literature Review ({selectedSeeds.length} seed{selectedSeeds.length !== 1 ? 's' : ''})
                  </button>
                </div>
              )}
            </>
          )}
        </div>
      </div>

      {/* Main Content Area */}
      <div className={`${getMainContentWidth()} flex flex-col items-center px-4 py-8 overflow-y-auto`}>
      {/* Logo */}
      <div className="mb-12">
        <Logo />
      </div>

      {/* Search Bar */}
      <form onSubmit={handleSearch} className="w-full max-w-2xl mb-4">
        <div className="flex items-center border border-gray-300 rounded-full shadow-sm hover:shadow-md transition-shadow focus-within:shadow-md focus-within:border-gray-400">
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            className="flex-1 px-6 py-3 text-base rounded-l-full outline-none"
            placeholder="Search papers, authors, or topics..."
            disabled={loading}
          />
          <button
            type="submit"
            disabled={loading}
            className="px-5 py-3 bg-blue-600 text-white rounded-r-full hover:bg-blue-700 disabled:opacity-50 disabled:cursor-not-allowed transition-colors flex items-center justify-center"
          >
            {loading ? (
              <svg className="animate-spin h-5 w-5" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
                <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
              </svg>
            ) : (
              <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" />
              </svg>
            )}
          </button>
        </div>
      </form>

      {/* Filter Toggle */}
      <div className="w-full max-w-2xl mb-4">
        <div className="flex items-center justify-between">
          <button
            onClick={() => setShowFilters(!showFilters)}
            className="flex items-center gap-2 text-sm text-gray-600 hover:text-gray-900"
          >
            <svg className={`w-4 h-4 transition-transform ${showFilters ? 'rotate-180' : ''}`} fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 9l-7 7-7-7" />
            </svg>
            <span>Advanced Filters</span>
            {hasActiveFilters && (
              <span className="px-2 py-0.5 bg-blue-100 text-blue-700 rounded-full text-xs">
                Active
              </span>
            )}
          </button>
          
          {/* Active Filters Display */}
          {hasActiveFilters && (
            <div className="flex flex-wrap gap-2 text-xs">
              <span className="text-gray-500">All filters must match:</span>
              {filters.yearMin && (
                <span className="px-2 py-0.5 bg-gray-200 text-gray-700 rounded">
                  Year ≥ {filters.yearMin}
                </span>
              )}
              {filters.yearMax && (
                <span className="px-2 py-0.5 bg-gray-200 text-gray-700 rounded">
                  Year ≤ {filters.yearMax}
                </span>
              )}
              {filters.authors && (
                <span className="px-2 py-0.5 bg-gray-200 text-gray-700 rounded">
                  Author: {filters.authors}
                </span>
              )}
              {filters.venue && (
                <span className="px-2 py-0.5 bg-gray-200 text-gray-700 rounded">
                  Venue: {filters.venue}
                </span>
              )}
              {filters.fieldsOfStudy && (
                <span className="px-2 py-0.5 bg-gray-200 text-gray-700 rounded">
                  Field: {filters.fieldsOfStudy}
                </span>
              )}
              {filters.openAccess && (
                <span className="px-2 py-0.5 bg-gray-200 text-gray-700 rounded">
                  Open Access
                </span>
              )}
              {filters.doi && (
                <span className="px-2 py-0.5 bg-gray-200 text-gray-700 rounded">
                  DOI: {filters.doi}
                </span>
              )}
              {filters.citationCountMin && (
                <span className="px-2 py-0.5 bg-gray-200 text-gray-700 rounded">
                  Citations ≥ {filters.citationCountMin}
                </span>
              )}
              {filters.sort !== 'relevance' && (
                <span className="px-2 py-0.5 bg-gray-200 text-gray-700 rounded">
                  Sort: {filters.sort === 'year' ? 'Year' : filters.sort === 'citationCount' ? 'Citations' : 'Relevance'}
                </span>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Filter Panel */}
      {showFilters && (
        <div className="w-full max-w-2xl mb-4 p-3 bg-gray-50 border border-gray-200 rounded-lg">
          <div className="mb-2 pb-2 border-b border-gray-300">
            <p className="text-xs text-gray-500">
              <strong>Note:</strong> All filters use AND logic
            </p>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
            {/* Year Range */}
            <div>
              <label className="block text-xs font-medium text-gray-700 mb-1">
                Year Range
              </label>
              <div className="flex gap-1">
                <input
                  type="number"
                  placeholder="Min"
                  value={filters.yearMin}
                  onChange={(e) => updateFilter('yearMin', e.target.value)}
                  className="flex-1 px-2 py-1.5 bg-white border border-gray-300 rounded text-xs"
                  min="1900"
                  max={new Date().getFullYear()}
                />
                <span className="self-center text-gray-400 text-xs">-</span>
                <input
                  type="number"
                  placeholder="Max"
                  value={filters.yearMax}
                  onChange={(e) => updateFilter('yearMax', e.target.value)}
                  className="flex-1 px-2 py-1.5 bg-white border border-gray-300 rounded text-xs"
                  min="1900"
                  max={new Date().getFullYear()}
                />
              </div>
            </div>

            {/* Authors */}
            <div>
              <label className="block text-xs font-medium text-gray-700 mb-1">
                Authors
              </label>
              <input
                type="text"
                placeholder="e.g., John Smith"
                value={filters.authors}
                onChange={(e) => updateFilter('authors', e.target.value)}
                className="w-full px-2 py-1.5 bg-white border border-gray-300 rounded text-xs"
              />
            </div>

            {/* Venue */}
            <div>
              <label className="block text-xs font-medium text-gray-700 mb-1">
                Venue
              </label>
              <input
                type="text"
                placeholder="e.g., NeurIPS"
                value={filters.venue}
                onChange={(e) => updateFilter('venue', e.target.value)}
                className="w-full px-2 py-1.5 bg-white border border-gray-300 rounded text-xs"
              />
            </div>

            {/* Fields of Study */}
            <div>
              <label className="block text-xs font-medium text-gray-700 mb-1">
                Field of Study
              </label>
              <select
                value={filters.fieldsOfStudy}
                onChange={(e) => updateFilter('fieldsOfStudy', e.target.value)}
                className="w-full px-2 py-1.5 bg-white border border-gray-300 rounded text-xs"
              >
                <option value="">All Fields</option>
                {COMMON_FIELDS_OF_STUDY.map(field => (
                  <option key={field} value={field}>{field}</option>
                ))}
              </select>
            </div>

            {/* DOI */}
            <div>
              <label className="block text-xs font-medium text-gray-700 mb-1">
                DOI
              </label>
              <input
                type="text"
                placeholder="10.1234/example"
                value={filters.doi}
                onChange={(e) => updateFilter('doi', e.target.value)}
                className="w-full px-2 py-1.5 bg-white border border-gray-300 rounded text-xs"
              />
            </div>

            {/* Citation Count Minimum */}
            <div>
              <label className="block text-xs font-medium text-gray-700 mb-1">
                Min Citations
              </label>
              <input
                type="number"
                placeholder="Minimum citations"
                value={filters.citationCountMin}
                onChange={(e) => updateFilter('citationCountMin', e.target.value)}
                className="w-full px-2 py-1.5 bg-white border border-gray-300 rounded text-xs"
                min="0"
              />
            </div>

            {/* Sort Order */}
            <div>
              <label className="block text-xs font-medium text-gray-700 mb-1">
                Sort By
              </label>
              <select
                value={filters.sort}
                onChange={(e) => updateFilter('sort', e.target.value)}
                className="w-full px-2 py-1.5 bg-white border border-gray-300 rounded text-xs"
              >
                <option value="relevance">Relevance</option>
                <option value="year">Year (Newest)</option>
                <option value="citationCount">Most Cited</option>
              </select>
            </div>

            {/* Open Access */}
            <div className="flex items-center">
              <label className="flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={filters.openAccess}
                  onChange={(e) => updateFilter('openAccess', e.target.checked)}
                  className="w-3.5 h-3.5 text-blue-600 border-gray-300 rounded"
                />
                <span className="text-xs font-medium text-gray-700">
                  Open Access Only
                </span>
              </label>
            </div>
          </div>

          {/* Clear Filters Button */}
          {hasActiveFilters && (
            <div className="col-span-full mt-2 pt-2 border-t border-gray-200">
              <button
                onClick={clearFilters}
                className="text-xs text-gray-600 hover:text-gray-900"
              >
                Clear all filters
              </button>
            </div>
          )}
        </div>
      )}

      {/* Tagline */}
      {papers.length === 0 && !loading && (
        <p className="text-green-700 text-lg font-normal">
          AI-Supported Deep Research for Literature Reviews
        </p>
      )}

      {/* Error Message */}
      {error && (
        <div className="w-full max-w-2xl mb-4 p-4 bg-red-50 border border-red-200 rounded-lg">
          <p className="text-red-800 text-sm">{error}</p>
        </div>
      )}


      {/* Search Results */}
      {papers.length > 0 && (
        <div className="w-full max-w-4xl mt-8">
          <h2 className="text-xl font-semibold text-gray-800 mb-4">
            Found {papers.length} paper{papers.length !== 1 ? 's' : ''}
            {hasActiveFilters && (
              <span className="text-sm font-normal text-gray-500 ml-2">
                (matching all filters)
              </span>
            )}
          </h2>
          <div className="space-y-4">
            {papers.map((paper) => {
              const isSelected = isPaperSelected(paper.id);
              return (
              <div
                key={paper.id}
                  className={`p-6 bg-white border rounded-lg shadow-sm hover:shadow-md transition-shadow ${
                    isSelected ? 'border-blue-500 border-2' : 'border-gray-200'
                  }`}
              >
                  <div className="flex items-start justify-between mb-2">
                    <h3 className="text-lg font-semibold text-gray-900 flex-1">
                  {paper.title}
                </h3>
                    {isSelected && (
                      <span className="ml-2 px-2 py-1 bg-blue-100 text-blue-700 rounded-full text-xs font-medium flex-shrink-0">
                        Seed
                      </span>
                    )}
                  </div>
                <div className="flex flex-wrap items-center gap-4 text-sm text-gray-600 mb-3">
                  <span>{paper.authorsString || (Array.isArray(paper.authors) ? paper.authors.join(', ') : paper.authors)}</span>
                  {paper.year && <span>• {paper.year}</span>}
                  <span>• {paper.venue}</span>
                  {paper.citationCount > 0 && (
                    <span>• {paper.citationCount} citation{paper.citationCount !== 1 ? 's' : ''}</span>
                  )}
                  {paper.fieldsOfStudy && paper.fieldsOfStudy.length > 0 && (
                    <span>• {paper.fieldsOfStudy.join(', ')}</span>
                  )}
                </div>
                {paper.abstract && (
                  <p className="text-sm text-gray-700 mb-3 line-clamp-3">
                    {paper.abstract}
                  </p>
                )}
                  <div className="flex gap-3 flex-wrap items-center">
                  {paper.citationCount > 0 && (
                    <span className="text-sm text-gray-700 font-medium">
                      {paper.citationCount} citation{paper.citationCount !== 1 ? 's' : ''}
                    </span>
                  )}
                  {paper.openAccessPdf && (
                    <a
                      href={paper.openAccessPdf}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="text-sm text-green-600 hover:text-green-800 hover:underline"
                    >
                      📄 Open Access PDF
                    </a>
                  )}
                  {paper.doi && (
                    <span className="text-sm text-gray-500">
                      DOI: {paper.doi}
                    </span>
                  )}
                    <button
                      onClick={() => isSelected ? removeSeed(paper.id) : addPaperAsSeed(paper)}
                      className={`ml-auto px-4 py-1.5 rounded-lg text-sm font-medium transition-colors ${
                        isSelected
                          ? 'bg-red-50 text-red-700 hover:bg-red-100'
                          : 'bg-blue-50 text-blue-700 hover:bg-blue-100'
                      }`}
                    >
                      {isSelected ? (
                        <span className="flex items-center gap-1">
                          <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 13l4 4L19 7" />
                          </svg>
                          Remove Seed
                        </span>
                      ) : (
                        <span className="flex items-center gap-1">
                          <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 4v16m8-8H4" />
                          </svg>
                          Add as Seed
                        </span>
                      )}
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
      </div>

      {/* Literature Review Modal */}
      <LiteratureReviewModal
        seedPapers={selectedSeeds}
        isOpen={showReviewModal}
        onClose={() => setShowReviewModal(false)}
        onStart={(params) => {
          setReviewParams(params);
          setShowReviewModal(false);
          setShowReviewViewer(true);
        }}
      />

      {/* Literature Review Viewer - Full Screen */}
      {showReviewViewer && reviewParams && (
        <LiteratureReviewViewer
          seedPapers={selectedSeeds.map(p => ({ id: p.id, title: p.title }))}
          maxPapers={reviewParams.maxPapers}
          topK={reviewParams.topK}
          promptQuery={reviewParams.promptQuery}
          storagePapers={storagePapers}
          onClose={() => {
            setShowReviewViewer(false);
            setReviewParams(null);
          }}
        />
      )}
    </div>
  );
}
