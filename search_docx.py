from docx import Document
import sys

def search_in_docx(file_path, search_terms):
    try:
        doc = Document(file_path)
        results = []
        
        for i, para in enumerate(doc.paragraphs):
            if any(term.lower() in para.text.lower() for term in search_terms):
                results.append(f"\nFound in paragraph {i+1}:\n{para.text}")
        
        return results if results else ["No matches found in the document."]
    except Exception as e:
        return [f"Error reading the document: {str(e)}"]

if __name__ == "__main__":
    import io
    import sys
    
    # Set stdout to handle unicode characters
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    
    if len(sys.argv) < 3:
        print("Usage: python search_docx.py <path_to_docx> <search_term1> [search_term2 ...]")
        sys.exit(1)
    
    file_path = sys.argv[1]
    search_terms = sys.argv[2:]
    
    print(f"Searching for {', '.join(search_terms)} in {file_path}...\n")
    
    results = search_in_docx(file_path, search_terms)
    for result in results:
        print(result)
