
import React, { useState, useEffect } from 'react';
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Textarea } from "@/components/ui/textarea";
import { Badge } from "@/components/ui/badge";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Search, Loader, FileText, Stethoscope, Brain, Zap, AlertCircle, CheckCircle } from "lucide-react";
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group";
import { Label } from "@/components/ui/label";
import { toast } from "@/hooks/use-toast";
import { useRagApi } from "@/hooks/useRagApi";
import { Alert, AlertDescription } from "@/components/ui/alert";

const Index = () => {
  const [query, setQuery] = useState('');
  const [method, setMethod] = useState('hybrid');
  const [answer, setAnswer] = useState('');
  const [retrievedDocs, setRetrievedDocs] = useState<string[]>([]);
  const [apiStatus, setApiStatus] = useState<'checking' | 'online' | 'offline'>('checking');

  const { queryRag, checkHealth, isLoading, error } = useRagApi();

  // Check API health on component mount
  useEffect(() => {
    const checkApiHealth = async () => {
      const isHealthy = await checkHealth();
      setApiStatus(isHealthy ? 'online' : 'offline');
    };
    
    checkApiHealth();
  }, [checkHealth]);

  const handleSubmit = async () => {
    if (!query.trim()) {
      toast({
        title: "Please enter a question",
        description: "A medical or biomedical question is required to proceed.",
        variant: "destructive"
      });
      return;
    }

    if (apiStatus === 'offline') {
      toast({
        title: "API Server Offline",
        description: "Please start the Python API server first.",
        variant: "destructive"
      });
      return;
    }

    try {
      const result = await queryRag({
        query: query.trim(),
        method,
        top_k: 5
      });

      if (result && result.success) {
        setAnswer(result.answer);
        setRetrievedDocs(result.retrieved_docs);
        
        toast({
          title: "Answer generated successfully",
          description: "Your medical question has been processed."
        });
      } else {
        throw new Error(result?.error || 'Failed to get response');
      }
    } catch (err) {
      toast({
        title: "Error processing question",
        description: error || "Please try again later.",
        variant: "destructive"
      });
    }
  };

  const getMethodIcon = (methodType: string) => {
    switch (methodType) {
      case 'bm25': return <Search className="h-4 w-4" />;
      case 'biobert': return <Brain className="h-4 w-4" />;
      case 'hybrid': return <Zap className="h-4 w-4" />;
      default: return <Search className="h-4 w-4" />;
    }
  };

  const getMethodDescription = (methodType: string) => {
    switch (methodType) {
      case 'bm25': return 'Fast keyword-based search through medical literature';
      case 'biobert': return 'AI-powered semantic understanding of biomedical concepts';
      case 'hybrid': return 'Combined approach for optimal accuracy and coverage';
      default: return '';
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-blue-50 via-white to-cyan-50">
      {/* Header */}
      <header className="bg-white border-b border-blue-100 shadow-sm">
        <div className="container mx-auto px-4 py-6">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              <div className="p-2 bg-blue-100 rounded-lg">
                <Stethoscope className="h-6 w-6 text-blue-600" />
              </div>
              <div>
                <h1 className="text-2xl font-bold text-gray-900">MedQA Assistant</h1>
                <p className="text-sm text-gray-600">Evidence-based medical question answering</p>
              </div>
            </div>
            
            {/* API Status Indicator */}
            <div className="flex items-center gap-2">
              {apiStatus === 'checking' && (
                <div className="flex items-center gap-2 text-gray-500">
                  <Loader className="h-4 w-4 animate-spin" />
                  <span className="text-sm">Checking API...</span>
                </div>
              )}
              {apiStatus === 'online' && (
                <div className="flex items-center gap-2 text-green-600">
                  <CheckCircle className="h-4 w-4" />
                  <span className="text-sm">API Online</span>
                </div>
              )}
              {apiStatus === 'offline' && (
                <div className="flex items-center gap-2 text-red-600">
                  <AlertCircle className="h-4 w-4" />
                  <span className="text-sm">API Offline</span>
                </div>
              )}
            </div>
          </div>
        </div>
      </header>

      <div className="container mx-auto px-4 py-8 max-w-6xl">
        {/* API Status Alert */}
        {apiStatus === 'offline' && (
          <Alert className="mb-6 border-orange-200 bg-orange-50">
            <AlertCircle className="h-4 w-4" />
            <AlertDescription className="text-orange-800">
              <strong>API Server Not Running:</strong> Please start the Python backend server by running <code className="bg-orange-100 px-1 rounded">python api/app.py</code> in your terminal.
            </AlertDescription>
          </Alert>
        )}

        <div className="grid lg:grid-cols-3 gap-8">
          {/* Left Column - Input & Controls */}
          <div className="lg:col-span-1 space-y-6">
            <Card className="border-blue-200 shadow-lg">
              <CardHeader className="bg-gradient-to-r from-blue-600 to-cyan-600 text-white rounded-t-lg">
                <CardTitle className="flex items-center gap-2">
                  <Search className="h-5 w-5" />
                  Ask Your Question
                </CardTitle>
                <CardDescription className="text-blue-100">
                  Enter your biomedical or health-related question
                </CardDescription>
              </CardHeader>
              <CardContent className="p-6 space-y-6">
                <div className="space-y-2">
                  <Label htmlFor="question" className="text-sm font-medium text-gray-700">
                    Medical Question
                  </Label>
                  <Textarea
                    id="question"
                    placeholder="e.g., What are the latest treatment options for type 2 diabetes?"
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                    className="min-h-[120px] border-gray-300 focus:border-blue-500 focus:ring-blue-500"
                    disabled={isLoading}
                  />
                </div>

                <div className="space-y-4">
                  <Label className="text-sm font-medium text-gray-700">Retrieval Method</Label>
                  <RadioGroup value={method} onValueChange={setMethod} disabled={isLoading}>
                    {[
                      { value: 'bm25', label: 'BM25 Search' },
                      { value: 'biobert', label: 'BioBERT AI' },
                      { value: 'hybrid', label: 'Hybrid (Recommended)' }
                    ].map((option) => (
                      <div key={option.value} className="flex items-start space-x-3 p-3 rounded-lg border border-gray-200 hover:bg-gray-50 transition-colors">
                        <RadioGroupItem value={option.value} id={option.value} className="mt-1" />
                        <div className="flex-1 space-y-1">
                          <Label htmlFor={option.value} className="flex items-center gap-2 font-medium cursor-pointer">
                            {getMethodIcon(option.value)}
                            {option.label}
                          </Label>
                          <p className="text-xs text-gray-600">
                            {getMethodDescription(option.value)}
                          </p>
                        </div>
                      </div>
                    ))}
                  </RadioGroup>
                </div>

                <Button 
                  onClick={handleSubmit} 
                  disabled={isLoading || !query.trim() || apiStatus === 'offline'}
                  className="w-full bg-gradient-to-r from-blue-600 to-cyan-600 hover:from-blue-700 hover:to-cyan-700 text-white font-medium py-3"
                >
                  {isLoading ? (
                    <div className="flex items-center gap-2">
                      <Loader className="h-4 w-4 animate-spin" />
                      Processing...
                    </div>
                  ) : (
                    <div className="flex items-center gap-2">
                      <Search className="h-4 w-4" />
                      Get Answer
                    </div>
                  )}
                </Button>
              </CardContent>
            </Card>
          </div>

          {/* Right Column - Results */}
          <div className="lg:col-span-2 space-y-6">
            {/* Answer Section */}
            {(answer || isLoading) && (
              <Card className="border-green-200 shadow-lg">
                <CardHeader className="bg-gradient-to-r from-green-600 to-emerald-600 text-white rounded-t-lg">
                  <CardTitle className="flex items-center gap-2">
                    <FileText className="h-5 w-5" />
                    Medical Answer
                  </CardTitle>
                  <CardDescription className="text-green-100">
                    Evidence-based response from medical literature
                  </CardDescription>
                </CardHeader>
                <CardContent className="p-6">
                  {isLoading ? (
                    <div className="space-y-4">
                      <div className="flex items-center gap-3 text-blue-600">
                        <Loader className="h-5 w-5 animate-spin" />
                        <span className="font-medium">Analyzing medical literature...</span>
                      </div>
                      <div className="space-y-2">
                        <div className="h-4 bg-gray-200 rounded animate-pulse"></div>
                        <div className="h-4 bg-gray-200 rounded animate-pulse w-4/5"></div>
                        <div className="h-4 bg-gray-200 rounded animate-pulse w-3/5"></div>
                      </div>
                    </div>
                  ) : (
                    <div className="prose max-w-none">
                      <div className="whitespace-pre-line text-gray-800 leading-relaxed">
                        {answer}
                      </div>
                    </div>
                  )}
                </CardContent>
              </Card>
            )}

            {/* Retrieved Documents */}
            {(retrievedDocs.length > 0 || isLoading) && (
              <Card className="border-purple-200 shadow-lg">
                <CardHeader className="bg-gradient-to-r from-purple-600 to-indigo-600 text-white rounded-t-lg">
                  <CardTitle className="flex items-center gap-2">
                    <FileText className="h-5 w-5" />
                    Source Documents
                  </CardTitle>
                  <CardDescription className="text-purple-100">
                    Research papers and articles used to generate this answer
                  </CardDescription>
                </CardHeader>
                <CardContent className="p-6">
                  {isLoading ? (
                    <div className="space-y-3">
                      {[1, 2, 3, 4, 5].map((i) => (
                        <div key={i} className="flex items-center gap-3 p-3 border border-gray-200 rounded-lg">
                          <div className="h-4 w-4 bg-gray-300 rounded animate-pulse"></div>
                          <div className="flex-1 space-y-1">
                            <div className="h-4 bg-gray-200 rounded animate-pulse"></div>
                            <div className="h-3 bg-gray-200 rounded animate-pulse w-3/4"></div>
                          </div>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <ScrollArea className="max-h-96">
                      <div className="space-y-3">
                        {retrievedDocs.map((doc, index) => (
                          <div key={index} className="flex items-start gap-3 p-4 border border-gray-200 rounded-lg hover:bg-gray-50 transition-colors">
                            <Badge variant="secondary" className="mt-1 text-xs">
                              {index + 1}
                            </Badge>
                            <div className="flex-1">
                              <p className="text-sm font-medium text-gray-900 leading-relaxed">
                                {doc.length > 200 ? `${doc.substring(0, 200)}...` : doc}
                              </p>
                            </div>
                          </div>
                        ))}
                      </div>
                    </ScrollArea>
                  )}
                </CardContent>
              </Card>
            )}

            {/* Instructions */}
            {!answer && !isLoading && (
              <Card className="border-gray-200 bg-gradient-to-r from-gray-50 to-gray-100">
                <CardContent className="p-6">
                  <div className="text-center space-y-4">
                    <div className="p-4 bg-white rounded-full w-16 h-16 mx-auto flex items-center justify-center">
                      <Stethoscope className="h-8 w-8 text-blue-600" />
                    </div>
                    <div>
                      <h3 className="text-lg font-semibold text-gray-900 mb-2">
                        Ready to Help
                      </h3>
                      <p className="text-gray-600 max-w-md mx-auto">
                        Enter your biomedical question above and select a retrieval method to get evidence-based answers from medical literature.
                      </p>
                    </div>
                  </div>
                </CardContent>
              </Card>
            )}
          </div>
        </div>
      </div>

      {/* Footer */}
      <footer className="bg-white border-t border-gray-200 mt-16">
        <div className="container mx-auto px-4 py-6">
          <div className="text-center text-sm text-gray-600">
            <p>This tool is for research purposes only. Always consult healthcare professionals for medical advice.</p>
          </div>
        </div>
      </footer>
    </div>
  );
};

export default Index;
