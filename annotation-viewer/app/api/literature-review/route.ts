import { NextRequest, NextResponse } from 'next/server';

interface SeedPaper {
  id: string;
  title?: string;
  doi?: string;
  authors?: string[];
  abstract?: string;
}

interface LiteratureReviewRequest {
  seed_papers: SeedPaper[];
  max_papers?: number;
  top_k?: number;
}

const LITERATURE_REVIEW_API_URL = process.env.LITERATURE_REVIEW_API_URL || 'http://localhost:8000';

export async function POST(request: NextRequest) {
  try {
    const body: LiteratureReviewRequest = await request.json();
    
    if (!body.seed_papers || body.seed_papers.length === 0) {
      return NextResponse.json(
        { error: 'At least one seed paper is required' },
        { status: 400 }
      );
    }

    // Call Python API
    const response = await fetch(`${LITERATURE_REVIEW_API_URL}/api/literature-review`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        seed_papers: body.seed_papers,
        max_papers: body.max_papers || 500,
        top_k: body.top_k || 5,
      }),
    });

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({ detail: 'Unknown error' }));
      return NextResponse.json(
        { error: errorData.detail || 'Failed to run literature review' },
        { status: response.status }
      );
    }

    const data = await response.json();
    return NextResponse.json(data);
    
  } catch (error: any) {
    console.error('Literature review error:', error);
    return NextResponse.json(
      { error: error.message || 'Failed to start literature review' },
      { status: 500 }
    );
  }
}

