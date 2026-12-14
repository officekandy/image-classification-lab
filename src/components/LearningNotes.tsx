const LESSONS = [
  {
    title: '1. Machine learning: learning from examples',
    content: (
      <>
        <p>
          A machine-learning model is a program that finds useful patterns in
          examples. Instead of writing every decision as a rule, we choose a
          learning method and provide data. The trained model then uses what it
          learned to produce an output for new inputs.
        </p>
        <p>
          A model has adjustable values called <strong>parameters</strong>. During
          training, a learning algorithm changes those values to reduce errors on
          the examples it sees. The goal is not to memorise those examples, but to
          work well on new ones.
        </p>
      </>
    ),
  },
  {
    title: '2. Different ways machines learn',
    content: (
      <ul>
        <li>
          <strong>Supervised learning:</strong> examples include a target answer,
          such as photos labelled “bird” or “plane”.
        </li>
        <li>
          <strong>Unsupervised learning:</strong> the method looks for structure
          without answer labels, such as grouping customers with similar habits.
        </li>
        <li>
          <strong>Self-supervised learning:</strong> a system creates a learning
          signal from the data itself, for example hiding part of a sentence and
          learning to predict it.
        </li>
        <li>
          <strong>Reinforcement learning:</strong> an agent tries actions and
          learns from rewards or penalties, as in a game-playing task.
        </li>
      </ul>
    ),
  },
  {
    title: '3. Classification, regression and generation',
    content: (
      <>
        <p>
          These are different kinds of machine-learning tasks. In{' '}
          <strong>classification</strong>, a model chooses among categories:
          “cat”, “dog” or “neither”. In <strong>regression</strong>, it estimates
          a number, such as tomorrow’s temperature or the length of a plant.
        </p>
        <p>
          A <strong>generative model</strong> learns patterns in data so it can
          create new examples, such as a paragraph, an image or a sound. The task
          determines what data, model and evaluation method make sense.
        </p>
      </>
    ),
  },
  {
    title: '4. Deep learning and neural networks',
    content: (
      <>
        <p>
          Deep learning is machine learning that uses neural networks with many
          layers. Each layer transforms information and passes it on. Early
          layers can represent simple patterns; later layers can combine them
          into more complex patterns.
        </p>
        <p>
          A <strong>convolutional neural network (CNN)</strong> is often used for
          images because it can detect patterns in nearby pixels.{' '}
          <strong>Transformer</strong> networks are widely used with language and
          other sequences because they can relate different parts of an input.
          Neither architecture is automatically right for every problem.
        </p>
      </>
    ),
  },
  {
    title: '5. How training changes a model',
    content: (
      <>
        <p>
          A <strong>loss function</strong> measures how far a model’s output is
          from the target answer. An <strong>optimizer</strong> uses that error
          to adjust the model’s parameters. Gradient descent is a common idea:
          take small steps in a direction that should reduce the loss.
        </p>
        <p>
          <strong>Backpropagation</strong> works out how each parameter
          contributed to the error, so the optimizer knows which way to adjust
          it. Training repeats this process over many examples. The loss is a
          useful signal, but a lower training loss alone does not prove a model
          will work well in the real world.
        </p>
      </>
    ),
  },
  {
    title: '6. Data, features and labels',
    content: (
      <>
        <p>
          Data are the examples a model learns from. A <strong>feature</strong>{' '}
          is information used to make a prediction; a <strong>label</strong> is
          the answer supplied for a supervised example. In an image task, pixels
          are inputs and a category can be the label.
        </p>
        <p>
          Data quality matters: errors, missing cases, duplicates or examples
          that do not represent the real task can teach misleading patterns.
          Keep training examples separate from validation and test examples.
          Using information from the test set while building a model is called{' '}
          <strong>data leakage</strong> and makes the final evaluation less
          trustworthy.
        </p>
      </>
    ),
  },
  {
    title: '7. Hyperparameters: choices made before training',
    content: (
      <>
        <p>
          Model parameters are learned from data. <strong>Hyperparameters</strong>{' '}
          are choices that control the learning process and are set by the
          person training the model.
        </p>
        <ul>
          <li>
            <strong>Learning rate:</strong> the size of the optimizer’s update.
            Too high can make learning unstable; too low can make it very slow.
          </li>
          <li>
            <strong>Epochs:</strong> how many times the training process passes
            through the training data.
          </li>
          <li>
            <strong>Batch size:</strong> how many examples are used to calculate
            one update.
          </li>
          <li>
            <strong>Regularization:</strong> methods that discourage a model
            from relying too heavily on details that only occur in its training
            examples.
          </li>
        </ul>
        <p>
          Change a small number of settings at a time and use validation results
          to compare them.
        </p>
      </>
    ),
  },
  {
    title: '8. Generalization, underfitting and overfitting',
    content: (
      <>
        <p>
          <strong>Generalization</strong> is how well a model works on new
          examples. If it has not learned enough to capture useful patterns, it
          may <strong>underfit</strong>. If it memorizes quirks of the training
          data instead of learning patterns that transfer, it may{' '}
          <strong>overfit</strong>.
        </p>
        <p>
          Compare training performance with validation performance. If training
          keeps improving while validation stops improving or gets worse, that
          can be a sign of overfitting. A separate test set gives a final check
          after decisions about the model are finished.
        </p>
      </>
    ),
  },
  {
    title: '9. Evaluating a classifier',
    content: (
      <>
        <p>
          <strong>Accuracy</strong> is the fraction of predictions that are
          correct. It can hide problems when one category is much more common
          than others. A confusion matrix counts which categories were predicted
          for examples from each true category.
        </p>
        <p>
          <strong>Precision</strong> asks how many examples predicted as a
          category really belong to it. <strong>Recall</strong> asks how many of
          the examples that really belong to it were found. The useful metric
          depends on the task and on the cost of different mistakes. A confidence
          score is not a guarantee of correctness. The <strong>F1 score</strong>
          combines precision and recall into one number, but it does not replace
          checking the kinds of mistakes that matter for the task.
        </p>
      </>
    ),
  },
  {
    title: '10. Bias, privacy and responsible use',
    content: (
      <>
        <p>
          Models reflect patterns in their data and design. If some people,
          places or situations are missing or misrepresented, the model may work
          worse for them. Ask who is represented, who may be affected by errors,
          and whether the model should be used for this decision at all.
        </p>
        <p>
          Use data only when you have permission to use it. Avoid collecting
          private or identifying information without a clear, appropriate reason.
          Explain a model’s limits, keep people involved in important decisions,
          and provide a way to challenge or correct harmful outcomes.
        </p>
      </>
    ),
  },
]

export function LearningNotes() {
  return (
    <section className="learning-notes" id="learning-notes" aria-labelledby="learning-title">
      <header className="learning-notes-header">
        <div>
          <p className="notes-kicker">Learning library</p>
          <h1 id="learning-title">Machine learning and deep learning</h1>
          <p className="subtitle">
            Core ideas, methods and questions for understanding how learning
            systems are built and evaluated.
          </p>
        </div>
      </header>
      <div className="learning-modules">
        {LESSONS.map((lesson, index) => (
          <details className="learning-module" key={lesson.title} open={index === 0}>
            <summary>{lesson.title}</summary>
            <div className="learning-module-content">{lesson.content}</div>
          </details>
        ))}
      </div>
    </section>
  )
}
