
import { useState } from 'react';

interface RagQueryRequest {
  query: string;
  method: string;
  top_k?: number;
}

interface RagQueryResponse {
  success: boolean;
  query: string;
  answer: string;
  retrieved_docs: string[];
  method: string;
  error?: string;
}

export const useRagApi = () => {
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const queryRag = async (request: RagQueryRequest): Promise<RagQueryResponse | null> => {
    setIsLoading(true);
    setError(null);

    try {
      const response = await fetch('http://localhost:5000/api/query', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(request),
      });

      if (!response.ok) {
        const errorData = await response.json();
        throw new Error(errorData.error || 'Failed to process query');
      }

      const data = await response.json();
      return data;
    } catch (err) {
      const errorMessage = err instanceof Error ? err.message : 'Unknown error occurred';
      setError(errorMessage);
      console.error('RAG API Error:', errorMessage);
      return null;
    } finally {
      setIsLoading(false);
    }
  };

  const checkHealth = async (): Promise<boolean> => {
    try {
      const response = await fetch('http://localhost:5000/api/health');
      return response.ok;
    } catch {
      return false;
    }
  };

  return {
    queryRag,
    checkHealth,
    isLoading,
    error,
  };
};
