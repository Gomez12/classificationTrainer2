# Part B — Active Task Definition

## B1. Objective

Task ID: translation. Version: 0.1.0.

Translate in all 12 directed pairs between Dutch (nl), French (fr), English (en) and German (de). Use context to resolve ambiguity and select domain terminology.

## B2. Inputs and references

Place original documents and exports in input/DirtyInputData/. Profile formats, languages, domains and provenance. Extract useful passages, terminology and usage examples. Monolingual sources are useful for building terminology coverage. Verify alignment and translation quality before using apparent bilingual passages as labeled examples.

Place reviewed translations and approved terms in input/GoldenInputData/. Keep source locations and record the domain, language pair and context where available. Store all task-specific assets, including models, caches and generated outputs, inside this task directory.

## B3. Request and result

The [request schema](deliverables/agenttrained/schemas/request.schema.json) requires sourcelanguage, targetlanguage, context and text. Use distinct lowercase language codes. Context can be empty or describe the domain, audience, surrounding passage or preferred terminology. Translate the supplied text, using context to interpret it. Preserve meaning, numbers, units, identifiers, placeholders and relevant formatting.

A successful [result](deliverables/agenttrained/schemas/result.schema.json) contains translation in the requested target language. Reject invalid requests at the interface boundary.

## B4. Training and evaluation

- Profile incoming files before selecting readers or a model. Track coverage by language, direction, domain, document and format.
- Keep related documents, translations and near duplicates in the same split. Reserve held-out documents before extracting training material or building glossaries.
- Compare candidates on matched examples. Report meaning, terminology, fluency and preservation of critical values for each direction. Include ambiguous terms whose correct translation changes with context. Accept valid alternative phrasings and use bilingual review for domain-specific cases.
- Confirm improvements on a frozen held-out set before selecting a release.
