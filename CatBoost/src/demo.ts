export const demoCsv = 'customer-lab.csv'

export const demoProfiles = {
  renewal: 'Renewal · two classes',
  outcome: 'Account outcome · three classes',
  spend: 'Next-month spend · regression',
} as const

export type DemoProfile = keyof typeof demoProfiles
