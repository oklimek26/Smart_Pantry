"""Additional product phrases. Explicit phrases only; no guess from brands or flavor words."""
import re
EXTRA={
 'maple_syrup':r'\b(?:pure\s+maple(?:\s+syrup)?|maple\s+syrup)\b',
 'tahini':r'\btahini\b', 'mustard':r'\b(?:dijon|stone\s+ground\s+mustard)\b',
 'broth':r'\b(?:chicken|beef|vegetable|bone)\s+(?:broth|stock)\b',
 'egg_whites':r'\begg\s+whites\b', 'heavy_whipping_cream':r'\b(?:heavy\s+whipping\s+cream|whipping\s+cream|heavy\s+cream)\b',
 'tortillas':r'\b(?:corn|flour|whole\s+wheat)\s+tortillas?\b',
 'hard_cider':r'\b(?:hard\s+cider|angry\s+orchard)\b', 'sour_cream':r'\bsour\s+cream\b',
 'coffee_creamer':r'\b(?:coffee\s+creamer|almond\s+creamer|caramel\s+creamer|coffee[- ]mate|international\s+delight)\b',
}
def install():
 import backend.pantry_text as pt
 import backend.package_ocr as po
 old=pt.match_line
 def match(text):
  if pt.NON_PRODUCT.search(text):return None
  for label,pattern in EXTRA.items():
   m=re.search(pattern,text,re.I)
   if m:return label,m.span()
  # Generic nutrition text isn't proof of the product name.
  if re.search(r'\b(?:percent daily value|total fat|total sugars|protein|calories|sodium|cholesterol|allergens?)\b',text,re.I):return None
  return old(text)
 po.match_line=match
 return match
