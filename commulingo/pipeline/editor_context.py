"""Compact author feedback; research stays within the shared stage budget."""
from commulingo.term_text import BLURB_MAX, DESCRIPTION_MAX, term_description

from .author_draft import SUBMIT_TOOL


def work_status(issues, draft, *, error='', error_kind=''):
    args = (draft or {}).get('args', {})
    fields = args.get('fields')
    if error_kind in {'citation', 'passages', 'missing_evidence'}:
        action = ('Check cached passages; correct evidence.<field>, or research the specific unsupported fact. '
                  'Resend fields only if their text also needs correction.')
        next_tool = 'commulingo_pipeline_cached_passages'
    elif draft:
        action = ('Send only corrected fields or evidence. Reuse saved sources for formatting repairs; '
                  'research only missing or conflicting facts.')
        next_tool = SUBMIT_TOOL
    else:
        action = 'Read relevant originals, then submit the supported edit or a reasoned no-edit decision.'
        next_tool = None
    return {
        'scope': [{'id':i['id'], 'field':i['field'], 'done_when':i['done_when']} for i in issues],
        'draft_saved': draft is not None,
        'saved_fields': sorted(fields) if isinstance(fields, dict) else [],
        'error_kind': error_kind or None, 'last_error': error or None,
        'next_tool': next_tool, 'next_action': action,
    }


def prose_budgets(schema, current=None):
    budgets = {field:{lang:{'draft_target':int(part['maxLength']*.8),
                            'hard_limit':part['maxLength']}
                      for lang,part in definition.get('properties',{}).items()
                      if lang in {'ko','en'} and part.get('maxLength')}
               for field,definition in schema['properties'].items()
               if any(p.get('maxLength') for lang,p in definition.get('properties',{}).items()
                      if lang in {'ko','en'})}
    if 'blurb' in schema['properties'] and 'definition' in budgets:
        # A term's cap covers blurb + ' ' + definition (commulingo/term_text.py): the
        # definition gets what the stored blurb leaves, or what a new one may take.
        stored = term_description({'blurb': (current or {}).get('blurb')})
        for lang, budget in budgets['definition'].items():
            blurb = len(stored[lang]) or BLURB_MAX[lang]
            room = DESCRIPTION_MAX[lang] - blurb - 1
            budget.update(draft_target=int(room*.8), hard_limit=room)
        budgets['blurb'] = {lang:{'draft_target':int(BLURB_MAX[lang]*.8), 'hard_limit':BLURB_MAX[lang]}
                            for lang in BLURB_MAX}
    return budgets
