// AI-use note: drafted with Perplexity Computer (an AI assistant) at the author's direction; reviewed and run by the author. See AI_USE_STATEMENT.md.
import * as S from '/home/user/.perplexity/skills/office/pptx/scripts/framework.mjs';

const deck = S.newDeck();
const REPO = { name: 'Project repository', url: 'https://github.com/Rmot1202/research-discovery-ml' };
const RDN = { name: 'Research Discovery Network', url: 'https://research-discovery-network.onrender.com/' };
const snap = (label) => ({ kind: 'snapshot', label });
const na = (r) => ({ notApplicable: r });
let page = 1;
const add = (fn, d, notes) => { const s = deck.addSlide(); fn(s, d); if (notes) s.addNotes(notes); return s; };

// 1 Cover
add(S.layouts.cover, {
  brand: 'CSCI 602 Advanced AI',
  kicker: 'FINAL PROJECT',
  title: 'Teaching a machine to file computer science research',
  subtitle: 'The machine learning behind the Research Discovery Network, measured on its own 117,784 papers',
  presenter: 'Raven Mott',
  date: 'Fall 2026',
}, `Hi, I'm Raven. My project looks at the machine learning inside the Research Discovery Network, a site I built that collects about 118,000 computer science papers so students can find research areas. I trained one new model, a classifier that files papers into arXiv fields, and I tested two parts the site already had: its subtopic clustering and the search behind its chat. Everything uses the site's own database, with no outside data.`);

// 2 Problem
add(S.layouts.takeaways, {
  frame: { kicker: 'PART 1 / PROBLEM', headline: 'Papers without an arXiv field need a model, not a keyword table', sources: [RDN], page: ++page },
  cards: [
    { heading: 'The problem', body: 'The site is organised by arXiv field. The 19,625 OpenAlex papers and typed ideas arrive without one and are filed by hand-written rules.' },
    { heading: 'Who benefits', body: 'Students choosing a research area, who never see misfiled papers, and the maintainer, who cannot file papers by hand.' },
    { heading: 'What is predicted', body: "The paper's primary field (38 classes) from title and abstract, with a probability for each so the site can show a top three." },
  ],
}, `On arXiv, the author picks the field. Papers from OpenAlex and ideas users type in don't have one, so the site uses a rule table today. That is rule-based AI from week 1. I wanted to see whether a learned model could do better using the whole abstract. The output is one of 38 fields plus probabilities, which matters because the site can show the top three and flag low confidence.`);

// 3 Data
add(S.layouts.metricEvidence, {
  frame: { kicker: 'PART 2 / DATA', headline: 'Cleaning left 96,910 labelled papers in 38 fields', note: 'No missing titles, abstracts, dates or categories. Dropped fields: Operating Systems (196) and General Literature (56).', sources: [RDN, REPO], page: ++page },
  metric: { value: '96,910', label: 'arXiv papers used for the classifier', context: 'From the site API, no outside data' },
  evidence: { heading: 'Cleaning steps', rows: [
    ['Records downloaded', '117,784'],
    ['Duplicates and short abstracts removed', '997'],
    ['OpenAlex papers set aside (no arXiv label)', '19,625'],
    ['Papers in fields under 300 dropped', '252'],
  ] },
}, `The data comes straight from my site's API, 117,784 records. There were no missing values, but 530 duplicate titles, mostly the same paper from both arXiv and OpenAlex, and 467 abstracts that were too short. The OpenAlex papers have no real arXiv label, so I kept them aside as the real-world test. That leaves 96,910 arXiv papers in 38 fields. The features are the title and abstract text, and the target is the author's primary category.`);

// 4 Imbalance
add(S.layouts.single, {
  frame: { kicker: 'PART 2 / EXPLORATORY ANALYSIS', headline: 'The largest field is 33 times the smallest, so macro-F1 is the main score', note: 'A model that always guesses Information Theory gets 11.1% accuracy but macro-F1 of 0.005.', sources: [REPO], page: ++page },
  chart: {
    type: 'bar',
    labels: ['Information Theory', 'Machine Learning', 'Artificial Intelligence', 'Computer Vision', 'Computation and Language', 'Graphics', 'Performance', 'Mathematical Software'],
    values: [10745, 9991, 8297, 7480, 4992, 356, 334, 323],
    highlight: 0,
    display: { kind: 'count' },
    meta: { metric: 'Papers per primary field', unit: 'papers', population: 'Clean arXiv papers, 5 largest and 3 smallest kept fields', geography: na('Global preprint server'), period: snap('Papers dated 1991 to 2026'), baseline: na('Composition only'), status: 'actual' },
  },
}, `This is the biggest data issue. Information Theory has 10,745 papers and Mathematical Software has 323. Because of that, accuracy alone is misleading: always guessing the biggest class gives 11 percent accuracy. Macro-F1 averages F1 over every class equally, so small fields count as much as big ones. That is my main metric from week 7. Also, 58 percent of papers list more than one field, so the label is partly a judgment call.`);

// 5 Pipeline
add(S.layouts.table, {
  frame: { kicker: 'PART 3 / METHOD', headline: 'Settings were chosen on validation, and the test set was scored only once', sources: [REPO], page: ++page },
  table: {
    headers: ['Step', 'What I did', 'Why'],
    rows: [
      ['Split', 'Stratified 70 / 15 / 15: 67,837 train, 14,536 validation, 14,537 test', 'Keeps every field in every split'],
      ['Text features', 'TF-IDF over words and two-word phrases, 200,000 terms, fitted on train only', 'No test information leaks into features'],
      ['Dense features', '256-dimension SVD of TF-IDF for the tree, forest and neural network', 'Keeps the slower models practical to train'],
      ['Models', 'Baseline, Naive Bayes, SVM, logistic regression, KNN, tree, forest, MLP', 'Covers syllabus weeks 3 to 9'],
      ['Final fit', 'Best setting retrained on train plus validation and saved with joblib', 'Uses all labelled data except test'],
    ],
    colW: [0.16, 0.5, 0.34],
  },
}, `I split the papers 70, 15, 15, stratified by field. The TF-IDF vectorizer is fitted on training data only so nothing leaks. Trees and the neural network got a 256-dimension SVD version, which is latent semantic analysis, because they can't handle 200,000 sparse columns. I tuned every model on validation and touched the test set once at the end. The final model is saved as a scikit-learn pipeline that takes raw text.`);

// 7 Tuning
add(S.layouts.table, {
  frame: { kicker: 'PART 3 / PARAMETER EXPERIMENTS', headline: 'Balanced class weights gave logistic regression its best validation score', sources: [REPO], page: ++page },
  table: {
    headers: ['Model', 'Settings tried', 'Validation macro-F1', 'What changed'],
    rows: [
      ['Logistic regression', 'C 4, C 16, C 16 balanced', '0.599 / 0.611 / 0.623', 'Balanced weights lift small fields'],
      ['Linear SVM', 'C 0.1, 0.3, 1.0', '0.571 / 0.604 / 0.616', 'Weaker regularisation helped'],
      ['Naive Bayes', 'alpha 0.1, 0.3, 1.0', '0.539 / 0.538 / 0.522', 'Less smoothing was better'],
      ['KNN', 'k 5, 15, 35', '0.557 / 0.571 / 0.570', 'Plateau after k = 15'],
      ['Decision tree', 'depth 15, 30', '0.293 / 0.278', 'Deeper tree overfits'],
      ['Random forest', 'min leaf 1, 3', '0.460 / 0.494', 'Larger leaves generalise better'],
    ],
    colW: [0.22, 0.27, 0.26, 0.25],
  },
}, `These are the parameter experiments, all scored on validation. For logistic regression, turning on balanced class weights gave the largest single gain, because it makes the model pay attention to small fields. Weaker regularisation helped the SVM. The deeper decision tree did worse on validation even though it fit training better, which is classic overfitting. The forest did better with a larger minimum leaf size. The MLP with 512 units scored 0.570.`);

// 6 Model comparison
add(S.layouts.single, {
  frame: { kicker: 'PART 4 / RESULTS', headline: 'Balanced logistic regression scores highest of eight models on held-out papers', note: 'Tree, forest and MLP use 256-dimension SVD features. The others use full TF-IDF. Test set: 14,537 papers.', sources: [REPO], page: ++page },
  chart: {
    type: 'bar',
    labels: ['Logistic regression', 'Linear SVM', 'KNN, k = 15', 'MLP, 512 units', 'Complement Naive Bayes', 'Random forest', 'Decision tree', 'Majority baseline'],
    values: [0.628, 0.604, 0.569, 0.563, 0.530, 0.491, 0.289, 0.005],
    highlight: 0,
    display: { kind: 'measure', decimals: 3 },
    meta: { metric: 'Test macro-F1', unit: 'score, 0 to 1', population: '14,537 held-out arXiv papers, 38 fields', geography: na('Not geographic'), period: snap('Single held-out test'), baseline: 'Majority-class baseline', status: 'actual' },
  },
}, `Here are all eight models on the test set, sorted by macro-F1. Balanced logistic regression wins at 0.628, with 70 percent accuracy. The SVM is close on accuracy but lower on macro-F1, and it gives no probabilities. KNN and the neural network land in the middle. A single decision tree is weakest, and the random forest recovers a lot of that by averaging trees. For sparse text with many informative words, a linear model over all the words is hard to beat. After retraining on train plus validation, the final model scores 0.632 macro-F1 and 0.702 accuracy.`);

// 8 Learning curve
add(S.layouts.commentary, {
  frame: { kicker: 'PART 4 / OVERFITTING', headline: 'Training scores stay near 1.0 while validation improves with more data', sources: [REPO], page: ++page },
  chart: {
    type: 'line',
    labels: ['2,035', '6,783', '20,351', '67,837'],
    series: [
      { name: 'Training', values: [1.0, 0.999, 0.996, 0.989] },
      { name: 'Validation', values: [0.355, 0.501, 0.586, 0.624] },
    ],
    meta: { metric: 'Macro-F1 by training-set size', unit: 'score, 0 to 1', population: 'Logistic regression, C = 16, balanced', geography: na('Not geographic'), period: { kind: 'numeric', label: 'Training papers', values: [2035, 6783, 20351, 67837] }, baseline: na('Training compared with validation'), status: 'actual' },
  },
  points: [
    'Training stays near 1.0: high variance',
    'Validation rises from 0.355 to 0.624',
    'MLP validation accuracy peaks by epoch 4 to 7',
  ],
}, `This learning curve answers the overfitting question. Training macro-F1 is basically 1.0 the whole time, so the model memorises its training papers. But validation keeps climbing as I add data, from 0.36 at 2,000 papers to 0.62 at 68,000, and it hasn't levelled off. So it's overfitting, not underfitting, and the fix is more labelled papers rather than a more complex model. The MLP's loss curve tells the same story.`);

// 9 Per-class
add(S.layouts.commentary, {
  frame: { kicker: 'PART 4 / ERRORS', headline: 'Fields with their own vocabulary score well while broad fields blur together', sources: [REPO], page: ++page },
  chart: {
    type: 'bar',
    labels: ['Information Theory', 'Robotics', 'Computer Vision', 'Other Computer Science', 'Performance', 'Mathematical Software'],
    values: [0.866, 0.852, 0.822, 0.389, 0.364, 0.353],
    highlight: 0,
    display: { kind: 'measure', decimals: 3 },
    meta: { metric: 'Test F1 per field', unit: 'score, 0 to 1', population: 'Top 3 and bottom 3 of 38 fields', geography: na('Not geographic'), period: snap('Held-out test'), baseline: na('Ranking'), status: 'actual' },
  },
  points: [
    'Top error: AI filed as Machine Learning (143 papers)',
    'Authors often cross-list these pairs, so many errors are defensible',
  ],
}, `Per field, the model does best where the vocabulary is distinctive: Information Theory, Robotics and Computer Vision are all above 0.8. It struggles with broad or catch-all fields like Other Computer Science, and with small fields that borrow words from bigger neighbours. The confusion matrix shows the top errors are AI versus Machine Learning and AI versus Computation and Language. Those are exactly the pairs authors cross-list, so many errors are arguable rather than wrong.`);

// 10 Definitions of correct
add(S.layouts.commentary, {
  frame: { kicker: 'PART 4 / USE', headline: 'Showing a top three with confidence makes the model useful despite 70% exact accuracy', sources: [REPO], page: ++page },
  chart: {
    type: 'column',
    labels: ['Exact primary field', 'Any listed field', 'True field in top 3'],
    values: [70.2, 79.3, 91.9],
    highlight: 2,
    display: { kind: 'percent', basis: 'points', decimals: 1 },
    meta: { metric: 'Final model test accuracy', unit: '% of test papers', population: '14,537 held-out arXiv papers', geography: na('Not geographic'), period: snap('Held-out test'), baseline: na('Three definitions of correct'), status: 'actual' },
  },
  points: [
    'At 60% confidence or more (67% of papers) it is right 82% of the time',
    'Below that it is right 47% of the time, so a person should check',
  ],
}, `What counts as correct matters. The exact author label is matched 70 percent of the time. If any field the author listed counts, it's 79 percent. The true field is in the top three 92 percent of the time. Confidence is also informative: above 60 percent confidence, it's right 82 percent of the time, and below that only 47 percent. So the sensible design is to show a top three and send low-confidence papers to a person.`);

// 11 Drift + OpenAlex
add(S.layouts.commentary, {
  frame: { kicker: 'PART 4 / LIMITATIONS', headline: 'Macro-F1 falls from 0.635 to 0.447 on newer papers, so retraining matters', note: 'Shift test: trained on 67,798 papers from 1991 to 2015, tested on held-out papers from the same years and on 27,921 papers from 2026.', sources: [REPO], page: ++page },
  chart: {
    type: 'column',
    labels: ['Same era, held out', 'Papers from 2026'],
    values: [0.635, 0.447],
    highlight: 1,
    display: { kind: 'measure', decimals: 3 },
    meta: { metric: 'Macro-F1', unit: 'score, 0 to 1', population: 'Model trained on 1991 to 2015 papers', geography: na('Not geographic'), period: snap('Train 1991 to 2015, test 2026'), baseline: 'Same-era held-out papers', status: 'actual' },
  },
  points: [
    'Machine Learning grew from 6% of old papers to 21% of 2026',
    'On OpenAlex papers the model agrees with the rule table only 39% of the time',
  ],
}, `This is the honest weak spot. When I trained only on old papers and tested on 2026 papers, macro-F1 fell from 0.64 to 0.45. The field mix changed and new vocabulary like LLMs and diffusion barely appears in old data. So a random split overstates future performance. On the real target, the OpenAlex papers, the model agrees with the site's rules only 39 percent of the time. Neither is ground truth, so the next step would be to hand-label a sample of those disagreements.`);

// 12 Existing site ML
add(S.layouts.table, {
  frame: { kicker: 'PART 4 / THE SITE’S EXISTING ML', headline: 'The site’s subtopics and chat search hold up, but short queries are weak', note: 'The subtopic test uses the 8 example papers the site shows per subtopic, so it is optimistic.', sources: [RDN, REPO], page: ++page },
  table: {
    headers: ['Component', 'Test', 'Result'],
    rows: [
      ['k-means subtopics (week 8)', 'Recover a paper’s subtopic from text, leave-one-out', '84% vs 20% chance'],
      ['k-means subtopics', 'Same subtopics from a different random seed', 'Agreement (ARI) 0.50'],
      ['Chat search (RAG, week 11)', 'Find a paper from its full title, in top 8', '95% (BM25 and site method)'],
      ['Chat search', 'Find a paper from 3 keywords, in top 8', '71% (BM25), 59% (TF-IDF)'],
    ],
    colW: [0.27, 0.45, 0.28],
  },
}, `I also tested two things the site already had, without recomputing its embeddings. The subtopics come from k-means. From text alone, a paper's subtopic can be recovered 84 percent of the time versus 20 percent chance, so the groups reflect real wording differences. But re-running with a different seed only gives 0.50 agreement, so the boundaries aren't fixed. For the chat's search step, a full title finds the paper 95 percent of the time, but three keywords drop that to about 71 percent. Short queries are where embeddings or query expansion would help most.`);

// 13 Responsible AI
add(S.layouts.takeaways, {
  frame: { kicker: 'PART 4 / RESPONSIBLE AI', headline: 'Small fields and new topics carry the most risk of being hidden', sources: [REPO], page: ++page },
  cards: [
    { heading: 'Bias', body: 'Training data is English arXiv preprints, shaped by when I imported papers. Small fields have lower recall, which can make niche research harder to find.' },
    { heading: 'Privacy', body: 'Data is public paper metadata. Author names, institutions and countries are not used as features. The browser demo predicts locally.' },
    { heading: 'Improvements', body: 'Retrain on recent papers, try the stored bge embeddings, predict several labels, and hand-label OpenAlex disagreements.' },
  ],
}, `For week 12, the biggest fairness risk is that small fields get lower recall, so a discovery tool could quietly hide niche research, and that compounds over time. The data is English arXiv only and its time coverage reflects my imports, not research activity. On privacy, I didn't use author or institution data as features. Improvements: retrain on a rolling window, use the site's stored embeddings, move to multi-label, and get human labels for OpenAlex.`);

// 14 Demo
add(S.layouts.takeaways, {
  frame: { kicker: 'PART 5 / DEMO', headline: 'Anyone can test the model in three places', sources: [REPO, { name: 'Story site', url: 'https://rmot1202.github.io/research-discovery-ml/' }], page: ++page },
  cards: [
    { heading: 'Streamlit app', body: 'Paste a title and abstract or upload a CSV. It shows the top five fields, the words behind the guess, and related papers from the live site.' },
    { heading: 'Story site', body: 'A compact copy of the model runs in the browser. It matches the full model on 199 of 200 papers and links to live subtopics.' },
    { heading: 'Notebook', body: 'Parts 1 to 5 end to end. It loads the saved joblib model and predicts fields for new abstracts.' },
  ],
}, `Now the demo. I'll paste an abstract into the Streamlit app. It shows the top five fields with probabilities and the words that pushed the prediction, then pulls related papers from my live site. The story site has a Try It section that runs a compact version of the model right in the browser and then asks the live site for subtopics and the research-gap score. Switch to the live demo here.`);

// 15 Closing
add(S.layouts.closing, {
  kicker: 'CONCLUSION',
  headline: 'Validate top-three suggestions on OpenAlex before replacing the keyword rules',
  steps: [
    { text: 'Hand-label a sample of OpenAlex disagreements', owner: 'Raven Mott', due: 'Spring 2027' },
    { text: 'Retrain monthly as new papers are imported', owner: 'Raven Mott', due: 'Ongoing' },
    { text: 'Compare against the stored bge embeddings', owner: 'Raven Mott', due: 'Spring 2027' },
  ],
  contact: 'AI use disclosed in AI_USE_STATEMENT.md · github.com/Rmot1202/research-discovery-ml',
}, `To wrap up: balanced logistic regression on TF-IDF gives 70 percent exact accuracy and 92 percent top three across 38 fields, beating every other model I tried. It overfits, it drifts over time, and it disagrees with the rules on OpenAlex papers, so it should be a top-three suggestion with confidence, not an automatic label. On AI use: I used Perplexity Computer to draft the code, figures and slides at my direction, and that is disclosed in the repo along with the chat transcript. Thank you, happy to take questions.`);

await deck.writeFile({ fileName: '/home/user/workspace/rdn-ml/docs/RDN_ML_Slides.pptx' });
console.log('warnings', JSON.stringify(S.warnings, null, 1));
console.log('diagnostics', JSON.stringify(S.diagnostics, null, 1));
