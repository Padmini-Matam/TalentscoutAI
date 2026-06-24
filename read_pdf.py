import sys
try:
    import PyPDF2
    with open(sys.argv[1], 'rb') as f:
        reader = PyPDF2.PdfReader(f)
        text = ''
        for page in reader.pages:
            text += page.extract_text() + '\n'
        with open('resume_text.txt', 'w', encoding='utf-8') as out:
            out.write(text)
        print("Success")
except Exception as e:
    print("Error:", e)
