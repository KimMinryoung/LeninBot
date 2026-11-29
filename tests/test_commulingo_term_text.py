"""A term's description is blurb + definition (commulingo/term_text.py)."""
import unittest

from commulingo import term_text as tt
from commulingo.review_handlers import review_risks
from jobs.kg_sync_commulingo import term_side

BLURB = {'ko': '전시 공산주의는 내전기 소비에트 정부의 경제 정책이다.',
         'en': 'War communism was the economic policy of the Soviet government during the Civil War.'}
DEFINITION = {'ko': '곡물 징발과 산업 국유화를 묶었다.', 'en': 'It combined grain requisitioning with nationalized industry.'}


class ComposeTests(unittest.TestCase):
    def test_join_skips_empty_parts(self):
        self.assertEqual(tt.compose_term_text(' 가. ', '나.'), '가. 나.')
        self.assertEqual(tt.compose_term_text('', '나.'), '나.')
        self.assertEqual(tt.term_description({'blurb': BLURB, 'definition': DEFINITION})['ko'],
                         BLURB['ko'] + ' ' + DEFINITION['ko'])
        self.assertEqual(tt.term_description({'definition': {'ko': ['가.', '나.']}})['ko'], '가. 나.')

    def test_kg_summary_carries_the_blurb(self):
        row = {'id': 'war-communism', 'term_ko': '전시 공산주의', 'period_label': '1918–1921',
               'blurb_ko': BLURB['ko'], 'definition_ko': DEFINITION['ko'], 'definition_en': DEFINITION['en']}
        self.assertEqual(term_side(row, [])['summary'], f"1918–1921. {BLURB['ko']} {DEFINITION['ko']}")
        self.assertEqual(term_side({'id': 'x', 'definition_en': 'Only English.'}, [])['summary'], 'Only English.')

    def test_classifier_reads_the_whole_description(self):
        from commulingo.classify import term_state
        state = term_state({'term': {'ko': '전시 공산주의', 'en': 'War communism'}, 'blurb': BLURB, 'definition': DEFINITION})
        self.assertEqual(state['definition']['en'], BLURB['en'] + ' ' + DEFINITION['en'])


class BlurbRuleTests(unittest.TestCase):
    def test_blurb_problem_mirrors_the_store(self):
        self.assertEqual(tt.blurb_problem('', 'ko'), '')
        self.assertEqual(tt.blurb_problem(BLURB['ko'], 'ko'), '')
        self.assertEqual(tt.blurb_problem('The U.S. policy of 1947.', 'en'), '')
        self.assertIn('one line', tt.blurb_problem('가.\n나.', 'ko'))
        self.assertIn('one sentence', tt.blurb_problem('정책이다. 내전기에 시행됐다.', 'ko'))
        self.assertIn('one sentence', tt.blurb_problem('It was a policy. It ended in 1921.', 'en'))
        self.assertIn('statement', tt.blurb_problem('무엇인가?', 'ko'))
        self.assertIn('at most 100', tt.blurb_problem('가' * 101, 'ko'))

    def test_edit_problems(self):
        self.assertEqual(tt.term_description_problem({'blurb': BLURB, 'definition': DEFINITION}), '')
        self.assertEqual(tt.term_description_problem({'body': {'ko': '본문', 'en': 'Body'}}), '')
        # A sent language merges over the stored one.
        self.assertEqual(tt.term_description_problem({'definition': {'en': 'New.'}},
                                                     {'blurb': BLURB, 'definition': DEFINITION}), '')
        self.assertIn('blurb is missing', tt.term_description_problem({'definition': DEFINITION}))
        self.assertIn('both languages or neither', tt.term_description_problem(
            {'blurb': {'ko': BLURB['ko'], 'en': ''}, 'definition': DEFINITION}))
        self.assertIn('repeats the blurb', tt.term_description_problem(
            {'blurb': BLURB, 'definition': {'ko': BLURB['ko'] + ' ' + DEFINITION['ko'], 'en': DEFINITION['en']}}))
        self.assertIn('over the 400 limit', tt.term_description_problem(
            {'blurb': BLURB, 'definition': {'ko': '가' * 380, 'en': DEFINITION['en']}}))
        self.assertIn('blurb.ko: one sentence', tt.term_description_problem(
            {'blurb': {'ko': '정책이다. 시행됐다.', 'en': BLURB['en']}, 'definition': DEFINITION}))


class WriterContractTests(unittest.TestCase):
    def test_term_tools_carry_the_blurb(self):
        from commulingo import people
        create = people.COMMULINGO_TERM_CREATE_TOOL['input_schema']['properties']['fields']
        self.assertIn('blurb', create['required'])
        self.assertEqual(create['properties']['blurb']['properties']['ko']['maxLength'], tt.BLURB_MAX['ko'])
        update = people.COMMULINGO_TERM_UPDATE_TOOL['input_schema']['properties']['fields']
        self.assertIn('blurb', update['properties'])
        self.assertIn('blurb', people._TERM_PATCH_KEYS)

    def test_missing_description_issue_counts_the_blurb(self):
        from commulingo.pipeline.issues import commission
        job = {'kind': 'term', 'action': 'update', 'reason': 'Commissioned definition', 'topics': ['definition'],
               'topic': 'definition', 'payload': {}}
        blurb_only = commission(job, {'blurb': BLURB, 'definition': {'ko': '', 'en': ''}})
        self.assertNotIn('missing:definition', [i['id'] for i in blurb_only])
        self.assertIn('missing:definition', [i['id'] for i in commission(job, {'definition': {'ko': '', 'en': ''}})])

    def test_moving_the_first_sentence_into_the_blurb_is_no_deletion(self):
        long_def = {'ko': BLURB['ko'] + ' ' + DEFINITION['ko'] + ' ' + '가' * 80,
                    'en': BLURB['en'] + ' ' + DEFINITION['en']}
        current = {'definition': long_def, 'blurb': {'ko': '', 'en': ''}}
        split = {'blurb': BLURB, 'definition': {'ko': long_def['ko'][len(BLURB['ko']) + 1:],
                                                'en': DEFINITION['en']}}
        row = {'target_type': 'term', 'action': 'update', 'patch_json': split}
        self.assertNotIn('large_deletion', review_risks(row, current))
        cut = {'target_type': 'term', 'action': 'update', 'patch_json': {'definition': {'ko': '짧다.', 'en': 'Short.'}}}
        self.assertIn('large_deletion', review_risks(cut, current))


if __name__ == '__main__':
    unittest.main()
