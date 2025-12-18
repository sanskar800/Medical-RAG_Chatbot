"""
Query understanding and classification module.
Helps distinguish between general vs specific medical queries.
"""

from typing import Dict, List
import re


class QueryClassifier:
    """Classify medical queries to improve retrieval."""
    
    def __init__(self):
        """Initialize query classifier."""
        # Disease-specific keywords
        self.specific_diseases = [
            'dengue', 'malaria', 'typhoid', 'tuberculosis', 'diabetes',
            'hypertension', 'pneumonia', 'asthma', 'copd', 'covid',
            'rheumatic fever', 'hepatitis', 'jaundice', 'meningitis'
        ]
        
        # General symptom keywords
        self.general_symptoms = [
            'fever', 'headache', 'cough', 'pain', 'nausea', 'vomiting',
            'diarrhea', 'fatigue', 'weakness', 'dizziness'
        ]
    
    def classify_query(self, query: str) -> Dict:
        """
        Classify query as general or disease-specific.
        
        Args:
            query: User query
            
        Returns:
            Dict with classification results
        """
        query_lower = query.lower()
        
        # Check for specific diseases
        mentioned_diseases = [
            disease for disease in self.specific_diseases
            if disease in query_lower
        ]
        
        # Check for general symptoms
        mentioned_symptoms = [
            symptom for symptom in self.general_symptoms
            if symptom in query_lower
        ]
        
        # Determine query type
        is_general = (
            len(mentioned_symptoms) > 0 and 
            len(mentioned_diseases) == 0 and
            self._is_general_question(query_lower)
        )
        
        is_specific = len(mentioned_diseases) > 0
        
        return {
            'is_general': is_general,
            'is_specific': is_specific,
            'diseases': mentioned_diseases,
            'symptoms': mentioned_symptoms,
            'query_type': 'general' if is_general else 'specific' if is_specific else 'mixed'
        }
    
    def _is_general_question(self, query: str) -> bool:
        """Check if question is asking for general guidance."""
        general_patterns = [
            r'\bhow to treat\b',
            r'\bwhat is the treatment\b',
            r'\bhow to manage\b',
            r'\bwhat to do\b',
            r'\bhow to cure\b',
            r'\btreatment for\b',
            r'\bmanagement of\b'
        ]
        
        return any(re.search(pattern, query) for pattern in general_patterns)
    
    def enhance_query(self, query: str, classification: Dict) -> str:
        """
        Enhance query based on classification.
        
        Args:
            query: Original query
            classification: Classification results
            
        Returns:
            Enhanced query
        """
        if classification['is_general'] and classification['symptoms']:
            # For general symptom queries, add context
            symptom = classification['symptoms'][0]
            return f"general management and treatment of {symptom} in adults"
        
        return query


class RelevanceFilter:
    """Filter retrieved chunks for relevance to query."""
    
    def __init__(self):
        """Initialize relevance filter."""
        self.classifier = QueryClassifier()
    
    def filter_chunks(self, query: str, chunks: List[Dict], 
                     min_relevance: float = 0.3) -> List[Dict]:
        """
        Filter chunks based on query classification.
        
        Args:
            query: User query
            chunks: Retrieved chunks
            min_relevance: Minimum relevance threshold
            
        Returns:
            Filtered chunks
        """
        classification = self.classifier.classify_query(query)
        
        # IMPORTANT: Only filter for truly GENERAL queries
        # If user asks about a specific disease, DON'T filter!
        if classification['is_general'] and not classification['is_specific']:
            # For general queries, filter out disease-specific chunks
            return self._filter_general_query(query, chunks, classification)
        
        # For specific disease queries, return all chunks (no filtering)
        return chunks
    
    def _filter_general_query(self, query: str, chunks: List[Dict], 
                             classification: Dict) -> List[Dict]:
        """Filter chunks for general queries."""
        query_lower = query.lower()
        filtered = []
        
        # Disease names to exclude (unless mentioned in query)
        # IMPORTANT: If user asks about a specific disease, don't filter it out!
        exclude_diseases = [
            d for d in self.classifier.specific_diseases
            if d not in query_lower  # Only exclude if NOT in the query
        ]
        
        for chunk in chunks:
            text_lower = chunk['text'].lower()
            
            # Count mentions of diseases that are NOT in the query
            irrelevant_disease_mentions = sum(
                1 for disease in exclude_diseases
                if disease in text_lower
            )
            
            # Skip if chunk mentions >2 different IRRELEVANT diseases
            if irrelevant_disease_mentions > 2:
                continue
            
            # Skip if chunk is about specific disease management for OTHER diseases
            # But allow if it's about the disease the user asked about
            skip_phrases = [
                'secondary prophylaxis',
                'specific treatment for',
                'diagnostic criteria for',
                'complications of',
                'differential diagnosis'
            ]
            
            # Check if these phrases are about an irrelevant disease
            should_skip = False
            for phrase in skip_phrases:
                if phrase in text_lower:
                    # Check if this is about a disease NOT in the query
                    for disease in exclude_diseases:
                        if disease in text_lower:
                            should_skip = True
                            break
                if should_skip:
                    break
            
            if should_skip:
                continue
            
            filtered.append(chunk)
        
        return filtered


if __name__ == "__main__":
    # Test
    classifier = QueryClassifier()
    
    test_queries = [
        "how to treat fever?",
        "what is the treatment for dengue fever?",
        "management of diabetes"
    ]
    
    for query in test_queries:
        result = classifier.classify_query(query)
        print(f"\nQuery: {query}")
        print(f"Type: {result['query_type']}")
        print(f"Diseases: {result['diseases']}")
        print(f"Symptoms: {result['symptoms']}")
