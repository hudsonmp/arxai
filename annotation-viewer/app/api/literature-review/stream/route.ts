import { NextRequest } from 'next/server';

interface SeedPaper {
  id: string;
  title?: string;
  doi?: string;
  authors?: string[];
  abstract?: string;
}

const LITERATURE_REVIEW_API_URL = process.env.LITERATURE_REVIEW_API_URL || 'http://localhost:8000';

export async function GET(request: NextRequest) {
  const searchParams = request.nextUrl.searchParams;
  const seedPapersParam = searchParams.get('seed_papers');
  const maxPapers = parseInt(searchParams.get('max_papers') || '500');
  const topK = parseInt(searchParams.get('top_k') || '5');
  const promptQuery = searchParams.get('prompt_query') || undefined;

  if (!seedPapersParam) {
    return new Response(
      JSON.stringify({ error: 'seed_papers parameter is required' }),
      {
        status: 400,
        headers: { 'Content-Type': 'application/json' },
      }
    );
  }

  let seedPapers: SeedPaper[];
  try {
    seedPapers = JSON.parse(seedPapersParam);
  } catch (e) {
    return new Response(
      JSON.stringify({ error: 'Invalid seed_papers JSON' }),
      {
        status: 400,
        headers: { 'Content-Type': 'application/json' },
      }
    );
  }

  // Create a ReadableStream for Server-Sent Events
  const stream = new ReadableStream({
    async start(controller) {
      const encoder = new TextEncoder();

      const sendEvent = (type: string, data: any) => {
        const message = `data: ${JSON.stringify({ type, ...data })}\n\n`;
        controller.enqueue(encoder.encode(message));
      };

      try {
        console.log('🚀 Calling Python API:', `${LITERATURE_REVIEW_API_URL}/api/literature-review/stream`);
        console.log('📋 Request body:', { seed_papers: seedPapers, max_papers: maxPapers, top_k: topK });
        
        // Call Python API with streaming - increase timeout for long-running operations
        const response = await fetch(`${LITERATURE_REVIEW_API_URL}/api/literature-review/stream`, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
          },
          body: JSON.stringify({
            seed_papers: seedPapers,
            max_papers: maxPapers,
            top_k: topK,
            prompt_query: promptQuery,
          }),
          // Increase timeout for streaming responses
          signal: AbortSignal.timeout(600000), // 10 minutes timeout
        });

        console.log('📡 Response status:', response.status, response.statusText);
        console.log('📡 Response headers:', Object.fromEntries(response.headers.entries()));

        if (!response.ok) {
          const errorData = await response.json().catch(() => ({ detail: 'Unknown error' }));
          console.error('❌ API error:', errorData);
          sendEvent('error', { message: errorData.detail || `Failed to start literature review (${response.status})` });
          controller.close();
          return;
        }

        // Stream the response from Python API
        const reader = response.body?.getReader();
        const decoder = new TextDecoder();

        if (!reader) {
          sendEvent('error', { message: 'No response body from server' });
          controller.close();
          return;
        }

        let buffer = '';

        while (true) {
          const { done, value } = await reader.read();

          if (done) {
            sendEvent('complete', {});
            controller.close();
            break;
          }

          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split('\n\n');
          buffer = lines.pop() || '';

          for (const line of lines) {
            if (line.startsWith('data: ')) {
              try {
                const data = JSON.parse(line.slice(6));
                console.log('📤 Forwarding event to client:', data.type, data.message || data.paper_id);
                // Forward the event to the client immediately
                const message = `data: ${JSON.stringify(data)}\n\n`;
                controller.enqueue(encoder.encode(message));
              } catch (e) {
                console.error('❌ Error parsing SSE data:', e, 'Line:', line);
              }
            } else if (line.trim() && !line.startsWith(':')) {
              // Handle non-data lines (like comments or empty lines)
              // Forward them as-is to maintain SSE format
              console.log('📝 Forwarding non-data line:', line);
              controller.enqueue(encoder.encode(line + '\n'));
            }
          }
        }
      } catch (error: any) {
        console.error('Stream error:', error);
        sendEvent('error', { message: error.message || 'Stream error occurred' });
        controller.close();
      }
    },
  });

  return new Response(stream, {
    headers: {
      'Content-Type': 'text/event-stream',
      'Cache-Control': 'no-cache',
      'Connection': 'keep-alive',
    },
  });
}

