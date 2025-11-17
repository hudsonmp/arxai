import { NextRequest, NextResponse } from 'next/server';

interface SearchFilters {
  query: string;
  year?: string;
  yearMin?: string;
  yearMax?: string;
  authors?: string;
  venue?: string;
  fieldsOfStudy?: string;
  openAccess?: boolean;
  doi?: string;
  citationCountMin?: string;
  sort?: 'relevance' | 'year' | 'citationCount';
  limit?: number;
}

function buildSearchUrl(filters: SearchFilters): string {
  const baseUrl = 'https://api.semanticscholar.org/graph/v1/paper/search';
  const params = new URLSearchParams();
  
  // Required: query - include author name in query if specified for better results
  let searchQuery = filters.query;
  if (filters.authors && filters.authors.trim()) {
    // Add author name to the query to help Semantic Scholar find relevant papers
    searchQuery = `${filters.query} ${filters.authors.trim()}`;
  }
  params.append('query', searchQuery);
  
  // IMPORTANT: Don't send filters to the API - Semantic Scholar's server-side filtering
  // is too strict and returns 0 results even when papers exist. We'll do all filtering
  // client-side instead to ensure we get results.
  
  // Only use sort if specified
  if (filters.sort) {
    params.append('sort', filters.sort);
  }
  
  // Fields to return - include author names
  params.append('fields', 'title,authors,year,venue,citationCount,abstract,url,externalIds,openAccessPdf,publicationTypes,fieldsOfStudy,authors.name');
  
  // Limit results - significantly increase limit when filters are active to ensure 
  // we get enough results to filter client-side
  const baseLimit = filters.limit || 10;
  const hasFilters = filters.year || filters.yearMin || filters.yearMax || 
                     filters.authors || filters.venue || filters.fieldsOfStudy || 
                     filters.openAccess || filters.doi || 
                     filters.citationCountMin;
  const limitWithFilters = hasFilters
    ? Math.max(baseLimit * 10, 100) // Get many more results when filtering to ensure we have enough
    : baseLimit;
  params.append('limit', String(limitWithFilters));
  
  return `${baseUrl}?${params.toString()}`;
}

async function searchWithRetry(filters: SearchFilters, maxRetries = 3): Promise<Response> {
  const apiUrl = buildSearchUrl(filters);
  
  for (let attempt = 0; attempt < maxRetries; attempt++) {
    try {
      const response = await fetch(apiUrl, {
        headers: {
          'Accept': 'application/json',
        },
      });

      // If rate limited, wait and retry
      if (response.status === 429) {
        const retryAfter = response.headers.get('Retry-After');
        const waitTime = retryAfter ? parseInt(retryAfter) * 1000 : Math.pow(2, attempt) * 1000;
        
        if (attempt < maxRetries - 1) {
          await new Promise(resolve => setTimeout(resolve, waitTime));
          continue;
        } else {
          throw new Error('Rate limit exceeded. Please try again in a few moments.');
        }
      }

      if (!response.ok) {
        throw new Error(`Semantic Scholar API error: ${response.status}`);
      }

      return response;
    } catch (error: any) {
      if (attempt === maxRetries - 1) {
        throw error;
      }
      // Wait before retrying
      await new Promise(resolve => setTimeout(resolve, Math.pow(2, attempt) * 1000));
    }
  }
  
  throw new Error('Failed to fetch from Semantic Scholar API');
}

export async function GET(request: NextRequest) {
  const searchParams = request.nextUrl.searchParams;
  const query = searchParams.get('q');

  if (!query) {
    return NextResponse.json({ error: 'Query parameter is required' }, { status: 400 });
  }

  // Extract filter parameters
  const filters: SearchFilters = {
    query,
    year: searchParams.get('year') || undefined,
    yearMin: searchParams.get('yearMin') || undefined,
    yearMax: searchParams.get('yearMax') || undefined,
    authors: searchParams.get('authors') || undefined,
    venue: searchParams.get('venue') || undefined,
    fieldsOfStudy: searchParams.get('fieldsOfStudy') || undefined,
    openAccess: searchParams.get('openAccess') === 'true',
    doi: searchParams.get('doi') || undefined,
    citationCountMin: searchParams.get('citationCountMin') || undefined,
    sort: (searchParams.get('sort') as SearchFilters['sort']) || 'relevance',
    limit: parseInt(searchParams.get('limit') || '10'),
  };

  try {
    const response = await searchWithRetry(filters);
    const data = await response.json();
    
    // Transform the data to a simpler format
    let papers = data.data?.map((paper: any) => {
      // Safely extract authors, filtering out undefined/null names
      // Handle both object format {name: "..."} and string format
      const authorNames = paper.authors?.map((a: any) => {
        if (typeof a === 'string') return a;
        return a?.name;
      }).filter((name: any) => name && typeof name === 'string') || [];
      
      return {
        id: paper.paperId,
        title: paper.title,
        authors: authorNames,
        authorsString: authorNames.length > 0 ? authorNames.join(', ') : 'Unknown authors',
        year: paper.year,
        venue: paper.venue || 'Unknown venue',
        citationCount: paper.citationCount || 0,
        abstract: paper.abstract || '',
        url: paper.url,
        doi: paper.externalIds?.DOI || null,
        openAccessPdf: paper.openAccessPdf?.url || null,
        publicationTypes: paper.publicationTypes || [],
        fieldsOfStudy: paper.fieldsOfStudy || [],
      };
    }) || [];

    // Client-side filtering to ensure strict AND logic
    // Filter by authors if specified (case-insensitive partial match with name variations)
    if (filters.authors && filters.authors.trim()) {
      const authorFilter = filters.authors.trim().toLowerCase();
      // Split filter into parts for better matching (e.g., "Ken Koedinger" -> ["ken", "koedinger"])
      const filterParts = authorFilter.split(/\s+/).filter(p => p.length > 0);
      
      const papersBeforeFilter = papers.length;
      papers = papers.filter((paper: any) => {
        // Check if any author name matches the filter
        if (!paper.authors || !Array.isArray(paper.authors) || paper.authors.length === 0) {
          return false;
        }
        const matches = paper.authors.some((author: string) => {
          // Skip undefined or null authors (shouldn't happen after our mapping, but be safe)
          if (!author || typeof author !== 'string') {
            return false;
          }
          const authorLower = author.toLowerCase();
          // Check if author name contains all parts of the filter
          // This handles variations like "Kenneth R. Koedinger" matching "Ken Koedinger"
          // Use every() to require all parts match, or if only one part, just check if it's included
          if (filterParts.length === 1) {
            return authorLower.includes(filterParts[0]);
          }
          return filterParts.every(part => authorLower.includes(part));
        });
        return matches;
      });
      
      // Debug logging (remove in production)
      if (papers.length === 0 && papersBeforeFilter > 0) {
        console.log(`Author filter "${filters.authors}" filtered out all ${papersBeforeFilter} papers`);
        console.log(`Filter parts:`, filterParts);
        if (papersBeforeFilter > 0) {
          const samplePaper = data.data?.[0];
          console.log(`Sample paper authors:`, samplePaper?.authors?.map((a: any) => a?.name));
        }
      }
    }

    // Filter by venue if specified (case-insensitive partial match)
    if (filters.venue && filters.venue.trim()) {
      const venueFilter = filters.venue.trim().toLowerCase();
      papers = papers.filter((paper: any) => 
        paper.venue && typeof paper.venue === 'string' && paper.venue.toLowerCase().includes(venueFilter)
      );
    }

    // Filter by fields of study if specified
    if (filters.fieldsOfStudy && filters.fieldsOfStudy.trim()) {
      const fieldFilter = filters.fieldsOfStudy.trim();
      papers = papers.filter((paper: any) => 
        paper.fieldsOfStudy && Array.isArray(paper.fieldsOfStudy) && paper.fieldsOfStudy.includes(fieldFilter)
      );
    }

    // Filter by open access if specified
    if (filters.openAccess) {
      papers = papers.filter((paper: any) => 
        paper.openAccessPdf !== null
      );
    }

    // Filter by exact year if specified
    if (filters.year) {
      const yearFilter = parseInt(filters.year);
      papers = papers.filter((paper: any) => {
        if (!paper.year) return false;
        return parseInt(paper.year) === yearFilter;
      });
    }

    // Filter by year range if specified
    if (filters.yearMin || filters.yearMax) {
      papers = papers.filter((paper: any) => {
        if (!paper.year) return false;
        const year = parseInt(paper.year);
        if (filters.yearMin && year < parseInt(filters.yearMin)) return false;
        if (filters.yearMax && year > parseInt(filters.yearMax)) return false;
        return true;
      });
    }

    // Filter by DOI if specified (exact match, case-insensitive)
    if (filters.doi && filters.doi.trim()) {
      const doiFilter = filters.doi.trim().toLowerCase();
      papers = papers.filter((paper: any) => 
        paper.doi && typeof paper.doi === 'string' && paper.doi.toLowerCase().includes(doiFilter)
      );
    }

    // Filter by citation count minimum if specified
    if (filters.citationCountMin) {
      papers = papers.filter((paper: any) => {
        const citations = paper.citationCount || 0;
        return citations >= parseInt(filters.citationCountMin!);
      });
    }

    return NextResponse.json({
      papers,
      total: papers.length,
      originalTotal: data.total || 0,
    });
  } catch (error: any) {
    console.error('Search error:', error);
    
    // Handle rate limiting specifically
    if (error.message.includes('Rate limit') || error.message.includes('429')) {
      return NextResponse.json(
        { 
          error: 'Too many requests. Please wait a moment and try again.',
          rateLimited: true 
        },
        { status: 429 }
      );
    }
    
    return NextResponse.json(
      { error: error.message || 'Failed to search papers' },
      { status: 500 }
    );
  }
}
