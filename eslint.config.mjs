import firebaseRulesPlugin from '@firebase/eslint-plugin-security-rules';

export default [
  {
    ignores: ['dist/**/*', 'node_modules/**/*', 'public/**/*', 'src/**/*', 'index.html']
  },
  firebaseRulesPlugin.configs['flat/recommended']
];
