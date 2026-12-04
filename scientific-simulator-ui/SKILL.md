---
name: scientific-simulator-ui
description: Design and refine scientific simulation interfaces with a clean, restrained, functional aesthetic. Use when building or improving the transfer orbit simulator frontend.
---

# Scientific Simulator UI Design

## Design objective

Create a clean, practical scientific application interface inspired by [Orbital Maneuver Simulator](https://www.orbitalmaneuversimulator.com/).

The application should look like professional engineering software rather than a generic AI-generated SaaS dashboard.

Prioritize usability, information density, scientific visualization, and clarity.

## 1. Overall visual direction

- Use a restrained, minimalist visual design.
- Prefer neutral backgrounds, particularly white, light gray, or very dark gray.
- Use one restrained accent color for interactive elements and important selections.
- Avoid excessive gradients, decorative backgrounds, glassmorphism, and glowing effects.
- Avoid oversized headings and marketing-style typography.
- Use subtle borders to separate functional sections.
- Use consistent spacing throughout the application.
- Avoid unnecessary rounded cards and excessive shadows.
- Do not add decorative icons unless they communicate useful information.

The interface should feel like a purpose-built engineering application.

## 2. Layout

- Put the application name and essential navigation in a compact header.
- Give the primary simulation visualization the most screen space.
- Place configuration controls in clearly organized panels.
- Keep related parameters together.
- Use compact forms with labels above or beside their inputs.
- Avoid unnecessary nested cards.
- Use a consistent alignment grid.
- Make good use of desktop screen space without stretching text and forms excessively.

For complex configuration pages, use collapsible sections where appropriate.

## 3. Scientific visualization

Scientific plots and simulations are the primary visual elements of the application.

- Use accurate axes, units, legends, and labels.
- Avoid unnecessary chart decorations.
- Use distinguishable and consistent colors for different trajectory objects.
- Make selected trajectories visually distinguishable.
- Provide useful hover information when appropriate.
- Allow the user to inspect numerical results.
- Ensure plots remain readable at different screen sizes.

The 3D trajectory visualization should receive more visual prominence than secondary interface elements.

## 4. Forms and controls

- Use straightforward input fields, dropdowns, checkboxes, and sliders.
- Clearly indicate units.
- Use sensible defaults.
- Group related parameters logically.
- Avoid excessively large controls.
- Provide validation and useful error messages.
- Do not hide important engineering parameters behind unnecessary interactions.

## 5. Typography

- Use a clean, highly readable sans-serif font.
- Maintain a small, consistent type scale.
- Use bold text sparingly for section headings and important values.
- Use monospaced typography for numerical output, coordinates, and technical data where appropriate.
- Avoid decorative display fonts.

## 6. Color palette

Use a restrained palette.

Suggested light theme:
- Main background: #FFFFFF
- Secondary background: #F5F6F7
- Primary text: #202124
- Secondary text: #666666
- Borders: #DADDE1
- Accent: #2563A6

Suggested dark theme:
- Main background: #17191C
- Secondary background: #22252A
- Primary text: #E8EAED
- Secondary text: #A0A5AD
- Borders: #383D44
- Accent: #6BA6DF

Use colors consistently. Do not introduce additional accent colors without a functional reason.

## 7. Avoid common AI-generated design patterns

Do not automatically introduce:
- Gradient hero sections.
- Large decorative headings.
- Excessive rounded cards.
- Glassmorphism.
- Glowing borders.
- Unnecessary animations.
- Random decorative icons.
- Oversized empty spaces.
- Generic SaaS dashboard layouts.
- Excessive use of pills and badges.
- Marketing copy or unnecessary descriptions.

Every element should serve a functional purpose.

## 8. Transfer Orbit Simulator-specific requirements

The application is a technical interplanetary mission design tool.

The interface should prioritize:

1. Mission configuration.
2. Departure and arrival orbit configuration.
3. Spacecraft and propulsion configuration.
4. Porkchop plot visualization.
5. Interactive 3D trajectory visualization.
6. Numerical trajectory information.

The porkchop plot and trajectory viewer should be treated as central application components, not decorative charts.

Use technical terminology accurately and display units consistently.

The application should accommodate complex mission parameters without making the interface feel cluttered.

## 9. Implementation rules

- Inspect the existing codebase before changing components.
- Reuse existing components and design tokens where practical.
- Do not rewrite application logic when only changing appearance.
- Preserve all existing functionality.
- Keep styling consistent across pages.
- Avoid unnecessary dependencies.
- Ensure accessibility, keyboard navigation, and responsive behavior.
- Test the interface after making changes.

## 10. Final quality standard

The finished interface should resemble mature scientific and engineering software: restrained, precise, functional, and easy to navigate.

When choosing between a visually elaborate design and a simpler functional design, prefer the simpler design.