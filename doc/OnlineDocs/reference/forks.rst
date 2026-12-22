Working with Forks and Branches
-------------------------------

All Pyomo development should be done on forks of the Pyomo
repository.  This section provides a brief primer on working with forks
and branches.

In order to fork the Pyomo repository, visit
https://github.com/Pyomo/pyomo, click the "Fork" button in the
upper right corner, and follow the instructions.

This primer discusses two recommended workflows for contributing
pull-requests to Pyomo. The first workflow, labeled
:ref:`forksgithubui`,
does not require the use of 'remotes', and
suggests updating your fork using the GitHub online UI. The second
workflow, labeled
:ref:`forksremotes`, outlines
a process that defines separate remotes for your fork and the main
Pyomo repository.

More information on git can be found at
https://git-scm.com/book/en/v2. Section 2.5 has information on working
with remotes.


.. _forksgithubui:

Working with my fork and the GitHub Online UI
+++++++++++++++++++++++++++++++++++++++++++++

After creating your fork (per the instructions above), you can
then clone your fork of the repository with

::

   git clone https://github.com/<username>/pyomo.git

For new development, we strongly recommend working on feature
branches. When you have a new feature to implement, create
the branch with the following.

::

   cd pyomo/     # to make sure you are in the folder managed by git
   git branch <branch_name>
   git checkout <branch_name>

Development can now be performed. When you are ready, commit
any changes you make to your local repository. This can be
done multiple times with informative commit messages for
different tasks in the feature development.

::

   git add <filename>
   git status  # to check that you have added the correct files
   git commit -m 'informative commit message to describe changes'

In order to push the changes in your local branch to a branch on your fork, use

::

   git push origin <branch_name>


When you have completed all the changes and are ready for a pull request, make
sure all the changes have been pushed to the branch <branch_name> on your fork.

* visit https://github.com/<username>/pyomo.
* Just above the list of files and directories in the repository,
  you should see a button that says "Branch: main". Click on
  this button, and choose the correct branch.
* Click the "New pull request" button just to the right of the
  "Branch: <branch_name>" button.
* Fill out the pull request template and click the green "Create
  pull request" button.

At times during your development, you may want to merge changes from
the Pyomo main development branch into the feature branch on your
fork and in your local clone of the repository.

Using GitHub UI to merge Pyomo main into a branch on your fork
****************************************************************

To update your fork, you will actually be merging a pull-request from
the head Pyomo repository into your fork.

* Visit https://github.com/Pyomo/pyomo.
* Click on the "New pull request" button just above the list of
  files and directories.
* You will see the title "Compare changes" with some small text
  below it which says "Compare changes across branches, commits,
  tags, and more below. If you need to, you can also compare
  across forks." Click the last part of this: "compare across
  forks".
* You should now see four buttons just below this: "base
  repository: Pyomo/pyomo", "base: main", "head repository:
  Pyomo/pyomo", and "compare: main". Click the leftmost button
  and choose "<username>/Pyomo".
* Then click the button which is second to the left, and choose
  the branch which you want to merge Pyomo main into. The four
  buttons should now read: "base repository: <username>/pyomo",
  "base: <branch_name>", "head repository: Pyomo/pyomo", and
  "compare: main". This is setting you up to merge a pull-request
  from Pyomo's main branch into your fork's <branch_name> branch.
* You should also now see a pull request template. If you fill out
  the pull request template and click "Create pull request", this
  will create a pull request which will update your fork and
  branch with any changes that have been made to the main branch
  of Pyomo.
* You can then merge the pull request by clicking the green "Merge
  pull request" button from your fork on GitHub.

.. _forksremotes:

Working with remotes and the git command-line
+++++++++++++++++++++++++++++++++++++++++++++

After you have created your fork, you can clone the fork and setup
git 'remotes' that allow you to merge changes from (and to) different
remote repositories. Below, we have included a set of recommendations,
but, of course, there are other valid GitHub workflows that you can
adopt.

The following commands show how to clone your fork and setup
two remotes, one for your fork, and one for the head Pyomo repository.

::

   git clone https://github.com/<username>/pyomo.git
   git remote rename origin my-fork
   git remote add head-pyomo https://github.com/pyomo/pyomo.git

Note, you can see a list of your remotes with

::

   git remote -v

The commands for creating a local branch and performing local commits
are the same as those listed in the previous section above. Below are
some common tasks based on this multi-remote setup.

If you have changes that have been committed to a local feature branch
(<branch_name>), you can push these changes to the branch on your fork
with,

::

   git push my-fork <branch_name>

In order to update a local branch with changes from a branch of the
Pyomo repository,

::

   git checkout <branch_to_update>
   git fetch head-pyomo
   git merge head-pyomo/<branch_to_update_from> --ff-only

The "--ff-only" only allows a merge if the merge can be done by a
fast-forward. If you do not require a fast-forward, you can drop this
option. The most common concrete example of this would be

::

   git checkout main
   git fetch head-pyomo
   git merge head-pyomo/main --ff-only

The above commands pull changes from the main branch of the head
Pyomo repository into the main branch of your local clone. To push
these changes to the main branch on your fork,

::

   git push my-fork main


Setting up your development environment
+++++++++++++++++++++++++++++++++++++++

After cloning your fork, you will want to install Pyomo from source.

Step 1 (recommended): Create a new ``conda`` environment.

::

   conda create --name pyomodev

You may change the environment name from ``pyomodev`` as you see fit.
Then activate the environment:

::

   conda activate pyomodev

Step 2 (optional): Install PyUtilib

The hard dependency on PyUtilib was removed in Pyomo 6.0.0. There is still a
soft dependency for any code related to ``pyomo.dataportal.plugins.sheet``.

If your contribution requires PyUtilib, you will likely need the main branch of
PyUtilib to contribute. Clone a copy of the repository in a new directory:

::

   git clone https://github.com/PyUtilib/pyutilib

Then in the directory containing the clone of PyUtilib run:

::

   python -m pip install -e .

Step 3: Install Pyomo

Finally, move to the directory containing the clone of your Pyomo fork and run:

::

  python -m pip install -e .[tests,docs,optional]

This command registers the cloned code with the active Python environment
(``pyomodev``) and installs all possible optional dependencies.
Using ``-e`` ensures that your changes to the source code for ``pyomo`` are
automatically used by the active environment. You can create another conda
environment to switch to alternate versions of pyomo (e.g., stable).

.. note::

   The ``optional`` and ``docs`` dependencies are not strictly required;
   however, we recommend installing them to ensure that a large number of
   tests can be run locally. Optional packages that are not available will
   cause tests to skip.
