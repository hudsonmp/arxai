import { NextRequest, NextResponse } from 'next/server';
import { supabase } from '@/lib/supabase';

export async function GET(request: NextRequest) {
  try {
    // List all files from both storage buckets
    const [originalsResult, annotatedResult] = await Promise.all([
      supabase.storage.from('arxai-originals').list('', {
        limit: 1000,
        sortBy: { column: 'created_at', order: 'desc' }
      }),
      supabase.storage.from('arxai-annotated').list('', {
        limit: 1000,
        sortBy: { column: 'created_at', order: 'desc' }
      })
    ]);

    // Handle errors gracefully - continue even if one bucket fails
    if (originalsResult.error) {
      console.error('Error listing originals:', originalsResult.error);
    }
    if (annotatedResult.error) {
      console.error('Error listing annotated:', annotatedResult.error);
    }

    // Get all paper IDs from both buckets (use empty array if error)
    const originalFiles = originalsResult.error ? [] : (originalsResult.data || []);
    const annotatedFiles = annotatedResult.error ? [] : (annotatedResult.data || []);
    
    // Extract paper IDs (remove .pdf extension)
    const originalPaperIds = new Set(
      originalFiles
        .filter(file => file.name.endsWith('.pdf'))
        .map(file => file.name.replace('.pdf', ''))
    );
    
    const annotatedPaperIds = new Set(
      annotatedFiles
        .filter(file => file.name.endsWith('.pdf'))
        .map(file => file.name.replace('.pdf', ''))
    );

    // Combine all paper IDs
    const allPaperIds = new Set([...originalPaperIds, ...annotatedPaperIds]);

    // Build paper objects with URLs
    const papers = Array.from(allPaperIds).map(paperId => {
      const hasOriginal = originalPaperIds.has(paperId);
      const hasAnnotated = annotatedPaperIds.has(paperId);
      
      // Get file metadata for created_at
      const originalFile = originalFiles.find(f => f.name === `${paperId}.pdf`);
      const annotatedFile = annotatedFiles.find(f => f.name === `${paperId}.pdf`);
      
      // Use the most recent created_at
      const createdAt = originalFile?.created_at || annotatedFile?.created_at || new Date().toISOString();

      return {
        id: paperId,
        originalUrl: hasOriginal 
          ? supabase.storage.from('arxai-originals').getPublicUrl(`${paperId}.pdf`).data.publicUrl
          : null,
        annotatedUrl: hasAnnotated
          ? supabase.storage.from('arxai-annotated').getPublicUrl(`${paperId}.pdf`).data.publicUrl
          : null,
        createdAt,
        hasOriginal,
        hasAnnotated,
      };
    });

    // Sort by created_at descending (newest first)
    papers.sort((a, b) => new Date(b.createdAt).getTime() - new Date(a.createdAt).getTime());

    return NextResponse.json({
      papers,
      total: papers.length,
    });
  } catch (error: any) {
    console.error('Error fetching papers from storage:', error);
    return NextResponse.json(
      { error: error.message || 'Failed to fetch papers from storage' },
      { status: 500 }
    );
  }
}

