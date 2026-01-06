from deep_translator import GoogleTranslator

def translate_text(text, dest_language):
    # Use GoogleTranslator from deep-translator to translate the text
    translated = GoogleTranslator(source='auto', target=dest_language).translate(text)
    return translated

if name == "main":
    # Get input from the user
    text_to_translate = input("Enter the text you want to translate: ")
    target_language = input("Enter the target language code (e.g., 'es' for Spanish, 'fr' for French): ")
    
    # Call the translation function
    translated_text = translate_text(text_to_translate, target_language)
    
    # Output the translated text
    print(f"Translated text: {translated_text}")